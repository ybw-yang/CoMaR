import argparse
import os
import sys
import time
sys.path.append(f'{os.environ["HOME"]}/anaconda3/envs/viplanner/lib/python3.8/site-packages/')


import rclpy
from rclpy.node import Node
import message_filters

from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from std_msgs.msg import Header, Int8, String
from geometry_msgs.msg import PoseStamped, Point, Pose
from visualization_msgs.msg import Marker

import cv2
from cv_bridge import CvBridge
import requests
import json
import base64
import threading

from robot_code.config_loader import build_server_url, default_config_path, load_robot_config


class VLNNode(Node):
    def __init__(self, config_path=None):
        super().__init__('data_collector_node')

        self.config = load_robot_config(config_path)
        ros_cfg = self.config["ros"]
        sync_cfg = self.config["sync"]

        self.server_url = build_server_url(self.config)
        robot_ip = self.config.get("robot", {}).get("robot_ip", "unknown")

        self.bridge = CvBridge()

        self.path_pub = self.create_publisher(Path, ros_cfg["path_topic"], 1)
        self.occupancy_pub = self.create_publisher(
            OccupancyGrid, ros_cfg.get("occupancy_topic", "/comar/occupancy_grid"), 1
        )
        self.goal_marker_pub = self.create_publisher(
            Marker, ros_cfg.get("goal_marker_topic", "/comar/goal_marker"), 1
        )
        self.stop_pub = self.create_publisher(Int8, ros_cfg["stop_topic"], 1)
        # Optional override for occupancy frame; leave empty to use server world frame.
        self.occupancy_frame_id = ros_cfg.get("occupancy_frame_id")

        rgb_topic = ros_cfg["rgb_topic"]
        depth_topic = ros_cfg["depth_topic"]
        odom_topic = ros_cfg["odom_topic"]

        self.get_logger().info(f"Subscribing to: {rgb_topic}, {depth_topic}, {odom_topic}")

        self.sub_rgb = message_filters.Subscriber(self, Image, rgb_topic)
        self.sub_depth = message_filters.Subscriber(self, Image, depth_topic)
        self.sub_odom = message_filters.Subscriber(self, Odometry, odom_topic)

        # --- 时间同步 ---
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.sub_rgb, self.sub_depth, self.sub_odom],
            queue_size=int(sync_cfg.get("queue_size", 50)),
            slop=float(sync_cfg.get("slop", 0.1)),
            allow_headerless=False
        )
        self.ts.registerCallback(self.sync_store_callback)

        # --- 最新数据缓存 & 状态 ---
        self._lock = threading.Lock()
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_odom = None
        self.have_data = False

        self.request_in_flight = False  # 是否有 HTTP 请求在等待响应
        self.pending_send = False       # 等待期间是否有新数据到来
        self.current_instruction = ""
        self.last_waypoints = None
        self.last_path_frame = "odom"
        self.comm_debug = bool(self.config.get("debug", {}).get("comm_debug", False))
        self._comm_seq = 0

        instruction_topic = ros_cfg.get("instruction_topic", "/vln/instruction")
        self.create_subscription(
            String, instruction_topic, self.instruction_callback, 10
        )

        self.get_logger().info(f"Robot IP (config): {robot_ip}")
        self.get_logger().info(f"Instruction topic: {instruction_topic}")
        self.get_logger().info(f"Target Server: {self.server_url}")
        if self.comm_debug:
            self.get_logger().info("Communication debug logging enabled ([Comm]).")

    def _comm_log(self, message: str) -> None:
        if self.comm_debug:
            self.get_logger().info(f"[Comm] {message}")

    def _instruction_preview(self, text: str) -> str:
        if not text:
            return "<none>"
        preview = text[:80]
        if len(text) > 80:
            preview += "..."
        return repr(preview)

    def publish_path(self, waypoints, header=Header(), frame_id=None):
        if not waypoints or len(waypoints) < 2:
            self.get_logger().warn(f"Skip path publish: invalid waypoints={waypoints}")
            return

        path_frame = frame_id or header.frame_id or "odom"
        path_msg = Path()
        path_msg.header.stamp = header.stamp
        path_msg.header.frame_id = path_frame
        for waypoint in waypoints:
            pose = PoseStamped()
            pose.header.stamp = header.stamp
            pose.header.frame_id = path_frame
            pose.pose.position.x = float(waypoint[0])
            pose.pose.position.y = float(waypoint[1])
            pose.pose.position.z = float(waypoint[2])
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)
        self.last_waypoints = waypoints
        self.last_path_frame = path_frame

    def publish_goal_marker(self, waypoints, header=Header(), frame_id=None):
        if not waypoints or len(waypoints) < 2:
            return
        goal = waypoints[1]
        marker_frame = frame_id or header.frame_id or "odom"
        marker = Marker()
        marker.header.stamp = header.stamp
        marker.header.frame_id = marker_frame
        marker.ns = "comar_goal"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(goal[0])
        marker.pose.position.y = float(goal[1])
        marker.pose.position.z = float(goal[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.35
        marker.scale.y = 0.35
        marker.scale.z = 0.35
        marker.color.r = 0.1
        marker.color.g = 1.0
        marker.color.b = 0.2
        marker.color.a = 0.9
        self.goal_marker_pub.publish(marker)

    def publish_occupancy_grid(self, grid_dict, header=Header(), frame_id=None):
        if not isinstance(grid_dict, dict):
            return
        data = grid_dict.get("data")
        if not data:
            return

        grid_frame = grid_dict.get("frame_id") or frame_id or self.occupancy_frame_id
        if not grid_frame:
            self.get_logger().warn("Skip occupancy publish: frame_id is unknown.")
            return

        msg = OccupancyGrid()
        msg.header.stamp = header.stamp
        msg.header.frame_id = grid_frame
        msg.info.resolution = float(grid_dict.get("resolution", 0.05))
        msg.info.width = int(grid_dict.get("width", 0))
        msg.info.height = int(grid_dict.get("height", 0))
        origin = grid_dict.get("origin", {})
        msg.info.origin.position.x = float(origin.get("x", 0.0))
        msg.info.origin.position.y = float(origin.get("y", 0.0))
        msg.info.origin.position.z = float(origin.get("z", 0.0))
        msg.info.origin.orientation.x = float(origin.get("qx", 0.0))
        msg.info.origin.orientation.y = float(origin.get("qy", 0.0))
        msg.info.origin.orientation.z = float(origin.get("qz", 0.0))
        msg.info.origin.orientation.w = float(origin.get("qw", 1.0))
        msg.data = [int(v) for v in data]
        self.occupancy_pub.publish(msg)
        self._comm_log(
            f"Published occupancy_grid frame={grid_frame} "
            f"origin=({msg.info.origin.position.x:.2f}, {msg.info.origin.position.y:.2f}) "
            f"size={msg.info.width}x{msg.info.height} res={msg.info.resolution}"
        )

    def _extract_subgoal(self, result_data: dict):
        """
        直接就是 subgoal
        """
        if not isinstance(result_data, dict):
            return None

        waypoints = result_data["subgoal"]['position']
        time_step = result_data["timestamp"]
        status = result_data["status"]

        return waypoints, status, time_step

    def instruction_callback(self, msg: String):
        text = msg.data.strip()
        with self._lock:
            self.current_instruction = text
        if text:
            self.get_logger().info(f"Received instruction: {text}")
        else:
            self.get_logger().warn("Received empty instruction; ignored.")

    # =========================
    # 1) 同步回调：更新缓存 + 触发发送
    # =========================
    def sync_store_callback(self, rgb_msg, depth_msg, odom_msg):
        start_send = False

        with self._lock:
            self.latest_rgb = rgb_msg
            self.latest_depth = depth_msg
            self.latest_odom = odom_msg
            self.have_data = True

            # 若正在等待响应，只标记“有新数据”
            if self.request_in_flight:
                self.pending_send = True
                self._comm_log("Buffered new observation while HTTP request in flight.")
            else:
                # 没有在途请求：立刻发
                start_send = True
                self.request_in_flight = True
                self.pending_send = False

        if start_send:
            self._spawn_http_thread()

    def _spawn_http_thread(self):
        t = threading.Thread(target=self._send_latest_payload, daemon=True)
        t.start()

    # =========================
    # 2) HTTP 发送线程
    # =========================
    def _send_latest_payload(self):
        # 取“发送瞬间”的最新缓存快照
        with self._lock:
            rgb_msg = self.latest_rgb
            depth_msg = self.latest_depth
            odom_msg = self.latest_odom
            instruction = self.current_instruction

        # 防御式检查
        if rgb_msg is None or depth_msg is None or odom_msg is None:
            self._finish_request()
            return

        try:
            timestamp_str = f"{rgb_msg.header.stamp.sec}.{rgb_msg.header.stamp.nanosec:09d}"

            # --- 1) RGB -> JPG Base64 ---
            cv_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            _, rgb_encoded = cv2.imencode('.jpg', cv_rgb)
            rgb_base64 = base64.b64encode(rgb_encoded.tobytes()).decode('utf-8')

            # --- 2) Depth -> PNG Base64 ---
            cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            _, depth_encoded = cv2.imencode('.png', cv_depth)
            depth_base64 = base64.b64encode(depth_encoded.tobytes()).decode('utf-8')

            # --- 3) Odom -> dict ---
            odom_dict = self.parse_odom_to_dict(odom_msg, timestamp_str)

            payload = {
                "timestamp": timestamp_str,
                "rgb_image": rgb_base64,
                "depth_image": depth_base64,
                "odometry": odom_dict,
                "instruction": instruction or None,
            }

            self._comm_seq += 1
            req_id = self._comm_seq
            pos = odom_dict["position"]
            self._comm_log(
                f"TX #{req_id} -> {self.server_url} ts={timestamp_str} "
                f"rgb={cv_rgb.shape[1]}x{cv_rgb.shape[0]} jpg={len(rgb_encoded)}B "
                f"depth={cv_depth.shape[1]}x{cv_depth.shape[0]} png={len(depth_encoded)}B "
                f"odom=({pos['x']:.3f},{pos['y']:.3f},{pos['z']:.3f}) "
                f"instr={self._instruction_preview(instruction)}"
            )

            t0 = time.monotonic()
            response = requests.post(self.server_url, json=payload, timeout=None)
            elapsed_ms = (time.monotonic() - t0) * 1000.0

            msg = Int8()
            msg.data = 0

            if response.status_code == 200:
                result_data = response.json()
                status = result_data.get("status", "unknown")
                self._comm_log(
                    f"RX #{req_id} http=200 elapsed={elapsed_ms:.1f}ms status={status}"
                )
                if status == "error":
                    self.get_logger().error(
                        f"Server error: {result_data.get('error', 'unknown')}"
                    )
                    return

                extracted = self._extract_subgoal(result_data)
                if extracted is None:
                    self.get_logger().warn(f"Invalid server response: {result_data}")
                    return

                waypoints, status, resp_ts = extracted
                path_frame = odom_msg.header.frame_id or "odom"
                occupancy_grid = result_data.get("occupancy_grid")
                depth_debug = result_data.get("depth_debug")
                if depth_debug and self.comm_debug:
                    self._comm_log(
                        f"RX #{req_id} depth_m=[{depth_debug.get('m_min', 0):.2f},"
                        f"{depth_debug.get('m_max', 0):.2f}] "
                        f"valid={depth_debug.get('valid_ratio', 0)*100:.0f}%"
                    )
                if occupancy_grid:
                    self.publish_occupancy_grid(
                        occupancy_grid,
                        header=odom_msg.header,
                        frame_id=occupancy_grid.get("frame_id"),
                    )
                if status not in ("waiting_instruction", "keep_subgoal"):
                    self._comm_log(
                        f"RX #{req_id} subgoal={waypoints} resp_ts={resp_ts}"
                    )
                if status == "waiting_instruction":
                    self.get_logger().info(
                        "Server waiting for instruction. "
                        "Publish to instruction topic to start navigation."
                    )
                elif status == "keep_subgoal":
                    self.get_logger().info("Keeping current subgoal; republishing last path/marker.")
                    if self.last_waypoints is not None:
                        self.publish_path(
                            self.last_waypoints,
                            header=odom_msg.header,
                            frame_id=self.last_path_frame,
                        )
                        self.publish_goal_marker(
                            self.last_waypoints,
                            header=odom_msg.header,
                            frame_id=self.last_path_frame,
                        )
                    else:
                        self.publish_path(waypoints, header=odom_msg.header, frame_id=path_frame)
                        self.publish_goal_marker(waypoints, header=odom_msg.header, frame_id=path_frame)
                elif status == "observe_rotate":
                    msg.data = 1
                    self.stop_pub.publish(msg)
                    self.publish_path(waypoints, header=odom_msg.header, frame_id=path_frame)
                    self.publish_goal_marker(waypoints, header=odom_msg.header, frame_id=path_frame)
                    self.get_logger().info(f"Published Observe & Rotate Path: {waypoints}.")
                elif status == "new_subgoal":
                    msg.data = 0
                    self.stop_pub.publish(msg)
                    self.publish_path(waypoints, header=odom_msg.header, frame_id=path_frame)
                    self.publish_goal_marker(waypoints, header=odom_msg.header, frame_id=path_frame)
                    self.get_logger().info(f"Published Subgoal: {waypoints}.")
                elif status == "stop":
                    msg.data = 2
                    self.stop_pub.publish(msg)
                    with self._lock:
                        self.current_instruction = ""
                    self.get_logger().info(
                        "Task finished. Publish a new instruction to start the next task."
                    )
            else:
                self._comm_log(
                    f"RX #{req_id} http={response.status_code} "
                    f"elapsed={elapsed_ms:.1f}ms body={response.text[:200]}"
                )
                self.get_logger().warn(f"Server returned status code: {response.status_code}")

        except requests.exceptions.RequestException as e:
            self.get_logger().error(f"HTTP Request failed: {e}")
            self._comm_log(f"ERR #{self._comm_seq} request failed: {e}")
        except Exception as e:
            self.get_logger().error(f"Error processing data: {str(e)}")
        finally:
            self._finish_request()

    # =========================
    # 3) 结束请求：如有新数据，立即再发最新
    # =========================
    def _finish_request(self):
        resend = False

        with self._lock:
            self.request_in_flight = False
            if self.pending_send and self.have_data:
                # 等待期间有新数据 -> 立刻补发最新
                self.pending_send = False
                self.request_in_flight = True
                resend = True

        if resend:
            self._comm_log("Resending latest observation after previous request finished.")
            self._spawn_http_thread()

    # =========================
    # 4) Odom 转 dict
    # =========================
    def parse_odom_to_dict(self, odom_msg, timestamp_str):
        pos = odom_msg.pose.pose.position
        ori = odom_msg.pose.pose.orientation
        vel_lin = odom_msg.twist.twist.linear
        vel_ang = odom_msg.twist.twist.angular

        return {
            "timestamp": timestamp_str,
            "frame_id": odom_msg.header.frame_id,
            "position": {"x": pos.x, "y": pos.y, "z": pos.z},
            "orientation": {"x": ori.x, "y": ori.y, "z": ori.z, "w": ori.w},
            "linear_velocity": {"x": vel_lin.x, "y": vel_lin.y, "z": vel_lin.z},
            "angular_velocity": {"x": vel_ang.x, "y": vel_ang.y, "z": vel_ang.z}
        }


def main(args=None):
    parser = argparse.ArgumentParser(description="CoMaR robot deployment node")
    parser.add_argument(
        "--config",
        default=None,
        help=f"Path to robot config.yaml (default: {default_config_path()})",
    )
    cli_args, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = VLNNode(config_path=cli_args.config)
    try:
        # 这里用普通 spin 就够了（HTTP 在独立线程，不会阻塞回调）
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
