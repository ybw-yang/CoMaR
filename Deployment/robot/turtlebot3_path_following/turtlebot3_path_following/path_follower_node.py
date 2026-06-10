import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Float32, Int8

PI = math.pi
EPS = 1e-5


def euler_from_quaternion(x, y, z, w):
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(PI / 2, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def normalize_angle(angle):
    if angle > PI:
        angle -= 2.0 * PI
    elif angle < -PI:
        angle += 2.0 * PI
    if angle > PI:
        angle -= 2.0 * PI
    elif angle < -PI:
        angle += 2.0 * PI
    return angle


class PathFollower(Node):
    """TurtleBot3 path follower ported from Deployment/robot/path_following."""

    def __init__(self):
        super().__init__('turtlebot3_path_follower')

        self._declare_parameters()
        self._load_parameters()

        self.look_ahead_dis += math.hypot(self.sensor_offset_x, self.sensor_offset_y)

        self.path = Path()
        self.path_init = False
        self.path_point_id = 0
        self.safety_stop = 0

        self.joy_speed = 0.0
        self.joy_speed_raw = 0.0
        self.joy_yaw = 0.0

        self.vehicle_x = 0.0
        self.vehicle_y = 0.0
        self.vehicle_z = 0.0
        self.vehicle_roll = 0.0
        self.vehicle_pitch = 0.0
        self.vehicle_yaw = 0.0

        self.vehicle_x_rec = 0.0
        self.vehicle_y_rec = 0.0
        self.vehicle_z_rec = 0.0
        self.vehicle_roll_rec = 0.0
        self.vehicle_pitch_rec = 0.0
        self.vehicle_yaw_rec = 0.0

        self.vehicle_yaw_rate = 0.0
        self.vehicle_speed = 0.0

        self.dir_momentum = 0.25
        self.last_diff_dir = 0.0
        self.odom_time = 0.0
        self.joy_time = 0.0
        self.slow_init_time = 0.0
        self.stop_init_time = 0.0
        self.nav_fwd = True
        self.switch_time = 0.0
        self.pub_skip_count = 0

        if self.autonomy_mode:
            self.joy_speed = self.autonomy_speed / self.max_speed
            self.joy_speed = max(0.0, min(1.0, self.joy_speed))

        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.create_subscription(Odometry, self.odom_topic, self.odom_callback, 10)
        self.create_subscription(Path, self.path_topic, self.path_callback, 5)
        self.create_subscription(Joy, '/joy', self.joystick_callback, 5)
        self.create_subscription(Float32, '/speed', self.speed_callback, 5)
        self.create_subscription(Int8, self.stop_topic, self.stop_callback, 5)

        self.timer = self.create_timer(0.01, self.control_loop_callback)

        self.get_logger().info(
            f'Following {self.path_topic}, odom {self.odom_topic}, '
            f'publishing {self.cmd_vel_topic}'
        )

    def _declare_parameters(self):
        defaults = {
            'sensorOffsetX': 0.0,
            'sensorOffsetY': 0.0,
            'pubSkipNum': 1,
            'twoWayDrive': False,
            'lookAheadDis': 0.25,
            'yawRateGain': 4.0,
            'stopYawRateGain': 4.0,
            'maxYawRate': 90.0,
            'maxSpeed': 0.22,
            'maxAccel': 1.0,
            'switchTimeThre': 1.0,
            'dirDiffThre': 0.7,
            'stopDisThre': 0.15,
            'slowDwnDisThre': 0.3,
            'useInclRateToSlow': False,
            'inclRateThre': 120.0,
            'slowRate1': 0.25,
            'slowRate2': 0.5,
            'slowTime1': 2.0,
            'slowTime2': 2.0,
            'useInclToStop': False,
            'inclThre': 45.0,
            'stopTime': 5.0,
            'noRotAtStop': False,
            'noRotAtGoal': True,
            'autonomyMode': True,
            'autonomySpeed': 0.22,
            'joyToSpeedDelay': 2.0,
            'odomTopic': '/odom',
            'cmdVelTopic': '/cmd_vel',
            'pathTopic': '/viplanner/path/world_frame',
            'stopTopic': '/stop',
            'baseFrame': 'base_footprint',
            'baseInverted': False,
            'relativeMode': False,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self):
        g = self.get_parameter
        self.sensor_offset_x = g('sensorOffsetX').value
        self.sensor_offset_y = g('sensorOffsetY').value
        self.pub_skip_num = int(g('pubSkipNum').value)
        self.two_way_drive = g('twoWayDrive').value
        self.look_ahead_dis = g('lookAheadDis').value
        self.yaw_rate_gain = g('yawRateGain').value
        self.stop_yaw_rate_gain = g('stopYawRateGain').value
        self.max_yaw_rate = g('maxYawRate').value
        self.max_speed = g('maxSpeed').value
        self.max_accel = g('maxAccel').value
        self.switch_time_thre = g('switchTimeThre').value
        self.dir_diff_thre = g('dirDiffThre').value
        self.stop_dis_thre = g('stopDisThre').value
        self.slow_dwn_dis_thre = g('slowDwnDisThre').value
        self.use_incl_rate_to_slow = g('useInclRateToSlow').value
        self.incl_rate_thre = g('inclRateThre').value
        self.slow_rate1 = g('slowRate1').value
        self.slow_rate2 = g('slowRate2').value
        self.slow_time1 = g('slowTime1').value
        self.slow_time2 = g('slowTime2').value
        self.use_incl_to_stop = g('useInclToStop').value
        self.incl_thre = g('inclThre').value
        self.stop_time = g('stopTime').value
        self.no_rot_at_stop = g('noRotAtStop').value
        self.no_rot_at_goal = g('noRotAtGoal').value
        self.autonomy_mode = g('autonomyMode').value
        self.autonomy_speed = g('autonomySpeed').value
        self.joy_to_speed_delay = g('joyToSpeedDelay').value
        self.odom_topic = g('odomTopic').value
        self.cmd_vel_topic = g('cmdVelTopic').value
        self.path_topic = g('pathTopic').value
        self.stop_topic = g('stopTopic').value
        self.base_frame = g('baseFrame').value
        self.base_inverted = g('baseInverted').value
        self.relative_mode = g('relativeMode').value

    def odom_callback(self, msg: Odometry):
        self.odom_time = self.get_clock().now().nanoseconds * 1e-9

        q = msg.pose.pose.orientation
        roll, pitch, yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
        self.vehicle_roll = roll
        self.vehicle_pitch = pitch
        self.vehicle_yaw = yaw
        self.vehicle_x = msg.pose.pose.position.x
        self.vehicle_y = msg.pose.pose.position.y
        self.vehicle_z = msg.pose.pose.position.z

        if (
            self.use_incl_to_stop
            and (
                abs(roll) > self.incl_thre * PI / 180.0
                or abs(pitch) > self.incl_thre * PI / 180.0
            )
        ):
            self.stop_init_time = self.odom_time

    def path_callback(self, msg: Path):
        self.path = msg
        if self.relative_mode:
            self.vehicle_x_rec = self.vehicle_x
            self.vehicle_y_rec = self.vehicle_y
            self.vehicle_z_rec = self.vehicle_z
            self.vehicle_roll_rec = self.vehicle_roll
            self.vehicle_pitch_rec = self.vehicle_pitch
            self.vehicle_yaw_rec = self.vehicle_yaw
        else:
            self.vehicle_x_rec = 0.0
            self.vehicle_y_rec = 0.0
            self.vehicle_z_rec = 0.0
            self.vehicle_roll_rec = 0.0
            self.vehicle_pitch_rec = 0.0
            self.vehicle_yaw_rec = 0.0

        self.path_point_id = 0
        self.path_init = True
        self.get_logger().info(f'Received path with {len(msg.poses)} poses.')

    def joystick_callback(self, joy: Joy):
        self.joy_time = self.get_clock().now().nanoseconds * 1e-9

        if len(joy.axes) < 5:
            return

        self.joy_speed_raw = math.sqrt(joy.axes[3] ** 2 + joy.axes[4] ** 2)
        self.joy_speed = min(1.0, self.joy_speed_raw)
        if joy.axes[4] == 0:
            self.joy_speed = 0.0
        self.joy_yaw = joy.axes[3]
        if self.joy_speed == 0 and self.no_rot_at_stop:
            self.joy_yaw = 0.0

        if joy.axes[4] < 0 and not self.two_way_drive:
            self.joy_speed = 0.0
            self.joy_yaw = 0.0

        if len(joy.axes) > 2:
            if joy.axes[2] > -0.1:
                self.autonomy_mode = False
            else:
                self.autonomy_mode = True

    def speed_callback(self, speed: Float32):
        speed_time = self.get_clock().now().nanoseconds * 1e-9
        if (
            self.autonomy_mode
            and speed_time - self.joy_time > self.joy_to_speed_delay
            and self.joy_speed_raw == 0
        ):
            self.joy_speed = speed.data / self.max_speed
            self.joy_speed = max(0.0, min(1.0, self.joy_speed))

    def stop_callback(self, stop: Int8):
        self.safety_stop = stop.data

    def control_loop_callback(self):
        if not self.path_init:
            return

        vehicle_x_rel = (
            math.cos(self.vehicle_yaw_rec) * (self.vehicle_x - self.vehicle_x_rec)
            + math.sin(self.vehicle_yaw_rec) * (self.vehicle_y - self.vehicle_y_rec)
        )
        vehicle_y_rel = (
            -math.sin(self.vehicle_yaw_rec) * (self.vehicle_x - self.vehicle_x_rec)
            + math.cos(self.vehicle_yaw_rec) * (self.vehicle_y - self.vehicle_y_rec)
        )

        path_size = len(self.path.poses)
        if path_size == 0:
            return

        end_pose = self.path.poses[path_size - 1].pose.position
        end_dis_x = end_pose.x - vehicle_x_rel
        end_dis_y = end_pose.y - vehicle_y_rel
        end_dis = math.hypot(end_dis_x, end_dis_y)

        while self.path_point_id < path_size - 1:
            pose = self.path.poses[self.path_point_id].pose.position
            dis_x = pose.x - vehicle_x_rel
            dis_y = pose.y - vehicle_y_rel
            dis = math.hypot(dis_x, dis_y)
            if dis < self.look_ahead_dis:
                self.path_point_id += 1
            else:
                break

        target = self.path.poses[self.path_point_id].pose.position
        dis_x = target.x - vehicle_x_rel
        dis_y = target.y - vehicle_y_rel
        dis = math.hypot(dis_x, dis_y)
        path_dir = math.atan2(dis_y, dis_x)

        dir_diff = self.vehicle_yaw - self.vehicle_yaw_rec - path_dir
        dir_diff = normalize_angle(dir_diff)

        if self.two_way_drive:
            now = self.get_clock().now().nanoseconds * 1e-9
            if abs(dir_diff) > PI / 2 and self.nav_fwd and now - self.switch_time > self.switch_time_thre:
                self.nav_fwd = False
                self.switch_time = now
            elif abs(dir_diff) < PI / 2 and not self.nav_fwd and now - self.switch_time > self.switch_time_thre:
                self.nav_fwd = True
                self.switch_time = now

        joy_speed2 = self.max_speed * self.joy_speed
        if not self.nav_fwd:
            dir_diff += PI
            dir_diff = normalize_angle(dir_diff)
            joy_speed2 *= -1

        if abs(dir_diff) > self.dir_diff_thre - EPS and dis > self.look_ahead_dis + EPS:
            if self.last_diff_dir - dir_diff > PI:
                dir_diff += 2 * PI
            elif self.last_diff_dir - dir_diff < -PI:
                dir_diff -= 2 * PI
            dir_diff = (1.0 - self.dir_momentum) * dir_diff + self.dir_momentum * self.last_diff_dir
            dir_diff = max(min(dir_diff, PI - EPS), -PI + EPS)
            self.last_diff_dir = dir_diff
        else:
            self.last_diff_dir = 0.0

        if abs(self.vehicle_speed) < 2.0 * self.max_accel / 100.0:
            self.vehicle_yaw_rate = -self.stop_yaw_rate_gain * dir_diff
        else:
            self.vehicle_yaw_rate = -self.yaw_rate_gain * dir_diff

        max_yaw_rate_rad = self.max_yaw_rate * PI / 180.0
        self.vehicle_yaw_rate = max(-max_yaw_rate_rad, min(max_yaw_rate_rad, self.vehicle_yaw_rate))

        if joy_speed2 == 0 and not self.autonomy_mode:
            self.vehicle_yaw_rate = self.max_yaw_rate * self.joy_yaw * PI / 180.0
        elif path_size <= 1 or (dis < self.stop_dis_thre and self.no_rot_at_goal):
            self.vehicle_yaw_rate = 0.0

        if path_size <= 1:
            joy_speed2 = 0.0
        elif end_dis / self.slow_dwn_dis_thre < self.joy_speed:
            joy_speed2 *= end_dis / self.slow_dwn_dis_thre

        joy_speed3 = joy_speed2
        if self.odom_time < self.slow_init_time + self.slow_time1 and self.slow_init_time > 0:
            joy_speed3 *= self.slow_rate1
        elif self.odom_time < self.slow_init_time + self.slow_time1 + self.slow_time2 and self.slow_init_time > 0:
            joy_speed3 *= self.slow_rate2

        if abs(dir_diff) < self.dir_diff_thre and dis > self.stop_dis_thre:
            if self.vehicle_speed < joy_speed3:
                self.vehicle_speed += self.max_accel / 100.0
            elif self.vehicle_speed > joy_speed3:
                self.vehicle_speed -= self.max_accel / 100.0
        else:
            if self.vehicle_speed > 0:
                self.vehicle_speed -= self.max_accel / 100.0
            elif self.vehicle_speed < 0:
                self.vehicle_speed += self.max_accel / 100.0

        if self.odom_time < self.stop_init_time + self.stop_time and self.stop_init_time > 0:
            self.vehicle_speed = 0.0
            self.vehicle_yaw_rate = 0.0

        if self.safety_stop >= 1:
            self.vehicle_speed = 0.0
        if self.safety_stop >= 2:
            self.vehicle_yaw_rate = 0.0

        self.pub_skip_count -= 1
        if self.pub_skip_count < 0:
            speed = self.vehicle_speed
            if abs(speed) <= self.max_accel / 100.0:
                speed = 0.0
            elif self.base_inverted:
                speed = -speed

            twist = Twist()
            twist.linear.x = speed
            twist.angular.z = self.vehicle_yaw_rate
            self.cmd_pub.publish(twist)
            self.pub_skip_count = self.pub_skip_num


def main(args=None):
    rclpy.init(args=args)
    node = PathFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
