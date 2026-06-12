import gc
import os
import sys
import random
import warnings
from collections import defaultdict
from typing import Dict, List
import jsonlines

import numpy as np
import math
import time
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parallel import DistributedDataParallel as DDP
from copy import deepcopy
import tqdm
from gym import Space
from habitat import Config, logger

from vlnce_baselines.common.aux_losses import AuxLosses
from vlnce_baselines.common.utils import extract_instruction_tokens
from vlnce_baselines.models.graph_utils import GraphMap, MAX_DIST, calculate_vp_rel_pos_fts
from vlnce_baselines.utils import reduce_loss

from .utils import get_camera_orientations12
from .utils import (
    length2mask, dir_angle_feature_with_ele,
)
from vlnce_baselines.common.utils import dis_to_con, gather_list_and_concat
from fastdtw import fastdtw

import torch.distributed as distr
import gzip
import json
from copy import deepcopy
from torch.cuda.amp import autocast, GradScaler
from vlnce_baselines.common.ops import pad_tensors_wgrad, gen_seq_masks
from torch.nn.utils.rnn import pad_sequence
import cv2
from PIL import Image
import vlnce_baselines.waypoint_networks.utils as utils
from .utils import get_camera_orientations12
from .utils import (
    length2mask, dir_angle_feature_with_ele )
from vlnce_baselines.common.utils import dis_to_con, gather_list_and_concat
from vlnce_baselines.waypoint_networks.semantic_grid import SemanticGrid
from vlnce_baselines.global_occ_map import GlobalOccGeoref
from vlnce_baselines.waypoint_networks import get_img_segmentor_from_options
from vlnce_baselines.waypoint_networks.resnetUnet import ResNetUNet
import vlnce_baselines.waypoint_networks.viz_utils as viz_utils
import matplotlib.pyplot as plt
from datetime import timedelta

from vlnce_baselines.models.Policy_ViewSelection_ETP import Net
from transformers import AutoTokenizer
from vlnce_baselines.config.paths import get_path

import cv2
from scipy.spatial.transform import Rotation as R

from fastapi import FastAPI
from pydantic import BaseModel, Field
import threading
import uvicorn
import base64
from typing import Optional, Any

from vlnce_baselines.pret_utils.mask import length_to_mask

class RLTrainer():
    def __init__(self, config=None):
        self.device = 'cuda'
        self.max_len = int(config['IL']['max_traj_len']) #  * 0.97 transfered gt path got 0.96 spl
        self.config = config
        self.batch_size = 1
        self.T_first = None
        self.position_first = None
        self.orientation_first = None
        self._spatial_memory_initialized = False

    def load_checkpoint(self, checkpoint_path, *args, **kwargs) -> Dict:
        return torch.load(checkpoint_path, *args, **kwargs)

        
    def _initialize_policy(
        self,
        config: Config,
        load_from_ckpt: bool,
    ):
    
        self.policy = Net(config['MODEL'])
        
        self.policy.net.vln_bert.feature_fields.load_state_dict(
            torch.load(get_path('feature_fields_3dff')), strict=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(get_path('bert_config'))

        n_object_classes = 27

        ## Load the pre-trained img segmentation model
        self.img_segmentor = get_img_segmentor_from_options(n_object_classes,1.0)
        self.img_segmentor = self.img_segmentor.to(self.device)

        self.img_segmentor = torch.nn.DataParallel(self.img_segmentor)

        checkpoint = torch.load(get_path('segm'))
        self.img_segmentor.load_state_dict(checkpoint['models']['img_segm_model'])         
        self.img_segmentor.eval()

        self.policy.net.occupancy_map_predictor = ResNetUNet(3,3,True)
        self.policy.net.semantic_map_predictor = ResNetUNet(n_object_classes+3,n_object_classes,True)
        self.policy.net.waypoint_predictor = ResNetUNet(n_object_classes+3,1,True)
        
        self.policy.net.rgb_encoder.eval()
        self.policy.net.occupancy_map_predictor.eval()
        self.policy.net.semantic_map_predictor.eval()
        self.policy.net.waypoint_predictor.eval()
        
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()
        self.mse_loss = torch.nn.MSELoss()

        # self.noise_filter = torch.nn.Conv2d(1, 1, (7, 7), padding=(3,3)).to(self.device)
        # noise_filter_weight = torch.ones(1,1,7,7).to(self.device) #/ (7.*7.)
        # self.noise_filter.weight = torch.nn.Parameter(noise_filter_weight)
        # self.noise_filter.eval()

        self.img_segm_size = (128,128)
        ## Build necessary info for ground-projecting the semantic segmentation
        self._xs, self._ys = torch.tensor(np.array(np.meshgrid(np.linspace(-1,1,self.img_segm_size[0]), np.linspace(1,-1,self.img_segm_size[1]))), device=self.device)
        self._xs = self._xs.reshape(1,self.img_segm_size[0],self.img_segm_size[1])
        self._ys = self._ys.reshape(1,self.img_segm_size[0],self.img_segm_size[1])
        _x, _y = torch.tensor(np.array(np.meshgrid(np.linspace(0, self.img_segm_size[0]-1, self.img_segm_size[0]), 
                                                    np.linspace(0, self.img_segm_size[1]-1, self.img_segm_size[1]))), device=self.device)
        _xy_img = torch.cat((_x.reshape(1,self.img_segm_size[0],self.img_segm_size[1]), _y.reshape(1,self.img_segm_size[0],self.img_segm_size[1])), dim=0)
        _points2D_step = _xy_img.reshape(2, -1)
        self._points2D_step = torch.transpose(_points2D_step, 0, 1) # Npoints x 2  

        self.policy.to(self.device)
        self.policy.net = torch.nn.DataParallel(self.policy.net.to(self.device),
            device_ids=[self.device], output_device=self.device)
            
        ckpt_dict = self.load_checkpoint(get_path('cwp_predictor'), map_location="cpu")           
        b = [key for key in ckpt_dict["state_dict"].keys()]
        for key in b:
            if 'rgb_encoder' in key:
                ckpt_dict['state_dict'].pop(key) 
        self.policy.load_state_dict(ckpt_dict["state_dict"],strict=False)
            
        if load_from_ckpt:
            ckpt_dict = self.load_checkpoint(config['IL']['ckpt_to_load'], map_location="cpu")           
            self.policy.load_state_dict(ckpt_dict["state_dict"],strict=False)
            start_iter = ckpt_dict["iteration"]

        # ===== FastAPI init =====
        self._init_fastapi()

        return start_iter
    
    class ProcessRequest(BaseModel):
        timestamp: str = Field(..., description="sec.nanosec string")
        rgb_image: str = Field(..., description="jpg base64")
        depth_image: str = Field(..., description="png base64 (likely uint16)")
        odometry: dict = Field(..., description="odom dict")
        instruction: Optional[str] = Field(
            default=None,
            description="Natural-language navigation instruction from robot client",
        )

    def _comm_debug_enabled(self) -> bool:
        return bool(self.config.get("COMM_DEBUG", False))

    def _comm_log(self, message: str) -> None:
        if self._comm_debug_enabled():
            print(f"[Comm] {message}")

    def _occ_grid_debug_enabled(self) -> bool:
        if self._comm_debug_enabled():
            return True
        return bool(self.config.get("DEPLOYMENT", {}).get("occ_grid_debug", False))

    def _summarize_subgoal(self, subgoal: Any) -> str:
        if not isinstance(subgoal, dict):
            return str(subgoal)[:120]
        pts = subgoal.get("position")
        if isinstance(pts, list) and len(pts) >= 2:
            return f"start={pts[0]}, goal={pts[1]}"
        return str(subgoal)[:120]

    def _init_fastapi(self):
        """
        适配发送端:
        - POST /process
            输入: {timestamp, rgb_image(jpg b64), depth_image(png b64), odometry}
            输出: subgoal/stop 等 dict
        """
        self.app = FastAPI(title="3DFF-RLTrainer-Server")

        # ---- observation slot ----
        self._obs_lock = threading.Lock()
        self._obs_event = threading.Event()
        self._latest_obs: Optional[dict] = None

        # ---- response slot (per request) ----
        self._resp_lock = threading.Lock()
        self._pending_resp_event: Optional[threading.Event] = None
        self._pending_resp_payload: Optional[dict] = None
        self._pending_timestamp: Optional[str] = None

        # ---- latest subgoal cache (optional) ----
        self._subgoal_lock = threading.Lock()
        self._latest_subgoal: Optional[dict] = None
        self._comm_seq = 0

        @self.app.post("/process")
        def process(req: RLTrainer.ProcessRequest):
            self._comm_seq += 1
            req_id = self._comm_seq
            t0 = time.monotonic()

            instr_preview = (req.instruction or "")[:80]
            if req.instruction and len(req.instruction) > 80:
                instr_preview += "..."
            pos = req.odometry.get("position", {})
            self._comm_log(
                f"RX #{req_id} ts={req.timestamp} "
                f"rgb_b64={len(req.rgb_image)}B depth_b64={len(req.depth_image)}B "
                f"odom=({pos.get('x', 0):.3f},{pos.get('y', 0):.3f},{pos.get('z', 0):.3f}) "
                f"instr={'<none>' if not req.instruction else repr(instr_preview)}"
            )

            # 1) decode images + odom -> location
            try:
                rgb_np = self._decode_rgb_b64(req.rgb_image)
                depth_np = self._decode_depth_b64(req.depth_image)
                location = self._odom_to_location(req.odometry)
                self._comm_log(
                    f"DECODE #{req_id} rgb={rgb_np.shape} depth={depth_np.shape}"
                )
            except Exception as e:
                self._comm_log(f"ERR #{req_id} decode failed: {e}")
                return {"timestamp": req.timestamp, "status": "error", "error": str(e)}

            # 2) register this request's response waiter
            resp_event = threading.Event()
            with self._resp_lock:
                self._pending_resp_event = resp_event
                self._pending_resp_payload = None
                self._pending_timestamp = req.timestamp

            # 3) store obs and wake rollout
            with self._obs_lock:
                self._latest_obs = {
                    "timestamp": req.timestamp,
                    "rgb_np": rgb_np,
                    "depth_np": depth_np,
                    "location": location,
                    "instruction": req.instruction,
                }
                self._obs_event.set()
            self._comm_log(f"WAIT #{req_id} rollout processing...")

            # 4) block until rollout publishes a response
            resp_event.wait()  # 发送端 timeout=None，这里也不主动超时

            with self._resp_lock:
                payload = self._pending_resp_payload
                # 清理当前 pending，避免下次误用
                self._pending_resp_event = None
                self._pending_resp_payload = None
                self._pending_timestamp = None

            # 防御式
            if payload is None:
                payload = {"timestamp": req.timestamp, "status": "error", "error": "empty response"}

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            status = payload.get("status", "unknown")
            subgoal_summary = self._summarize_subgoal(payload.get("subgoal"))
            self._comm_log(
                f"TX #{req_id} status={status} elapsed={elapsed_ms:.1f}ms "
                f"subgoal={subgoal_summary}"
            )
            return payload

        # 端口默认对齐你的发送端
        host = "0.0.0.0"
        port = 5000
        if isinstance(self.config, dict):
            port = int(self.config.get("FASTAPI_PORT", 5000))

        self._fastapi_thread = threading.Thread(
            target=self._run_fastapi,
            args=(host, port),
            daemon=True
        )
        self._fastapi_thread.start()

    def _run_fastapi(self, host: str, port: int):
        # 单 worker 避免多进程状态不同步
        uvicorn.run(self.app, host=host, port=port, log_level="warning", workers=1)

    # ---------- decode helpers ----------

    def _decode_rgb_b64(self, b64_str: str) -> np.ndarray:
        data = base64.b64decode(b64_str)
        arr = np.frombuffer(data, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Failed to decode rgb jpg")
        # 发送端是 bgr8 -> jpg，所以这里转成 RGB 更安全
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return img_rgb

    def _decode_depth_b64(self, b64_str: str) -> np.ndarray:
        data = base64.b64decode(b64_str)
        arr = np.frombuffer(data, dtype=np.uint8)
        depth = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError("Failed to decode depth png")
        return depth.astype(np.float32)

    def _depth_to_meters(self, depth_np: np.ndarray) -> np.ndarray:
        """Convert raw depth to meters. Auto-detect mm vs m when unit is 'auto'."""
        depth = np.array(depth_np, dtype=np.float32)
        depth[~np.isfinite(depth)] = 0.0

        camera_cfg = self.config.get("CAMERA", {})
        unit = str(camera_cfg.get("depth_unit", "auto")).lower()
        valid = depth > 0
        if np.any(valid):
            if unit == "mm":
                depth = depth * 0.001
            elif unit == "m":
                pass
            elif np.median(depth[valid]) > 20.0:
                depth = depth * 0.001

        depth[depth > 10.0] = 0.0
        return depth

    def _nearest_valid_depth(self, depth: torch.Tensor, default: float = 5.0) -> float:
        valid = depth[depth > 0.01]
        if valid.numel() == 0:
            print(
                "[Depth] Warning: no valid depth pixels after filtering; "
                f"using default collision_distance={default}m"
            )
            return default
        return valid.min().item()

    def _compute_depth_stats(self, raw_depth: np.ndarray, depth_m: np.ndarray) -> dict:
        raw = np.array(raw_depth, dtype=np.float32)
        meters = np.array(depth_m, dtype=np.float32)
        raw_valid = raw[np.isfinite(raw) & (raw > 0)]
        m_valid = meters[np.isfinite(meters) & (meters > 0.01)]
        unit = str(self.config.get("CAMERA", {}).get("depth_unit", "auto"))
        if unit == "auto" and raw_valid.size > 0 and np.median(raw_valid) > 20.0:
            unit = "mm (auto)"
        elif unit == "auto":
            unit = "m (auto)"
        return {
            "unit": unit,
            "raw_min": float(raw_valid.min()) if raw_valid.size else 0.0,
            "raw_max": float(raw_valid.max()) if raw_valid.size else 0.0,
            "raw_median": float(np.median(raw_valid)) if raw_valid.size else 0.0,
            "m_min": float(m_valid.min()) if m_valid.size else 0.0,
            "m_max": float(m_valid.max()) if m_valid.size else 0.0,
            "m_median": float(np.median(m_valid)) if m_valid.size else 0.0,
            "valid_ratio": float(m_valid.size / meters.size) if meters.size else 0.0,
        }

    def _depth_colormap_rgb(self, depth_m: np.ndarray) -> np.ndarray:
        """Normalize depth in meters to a JET colormap image (RGB uint8)."""
        valid = depth_m[(depth_m > 0.01) & np.isfinite(depth_m)]
        if valid.size == 0:
            return np.zeros((*depth_m.shape, 3), dtype=np.uint8)
        vmin = float(np.percentile(valid, 5))
        vmax = float(np.percentile(valid, 95))
        if vmax <= vmin:
            vmax = vmin + 0.5
        norm = np.clip((depth_m - vmin) / (vmax - vmin), 0.0, 1.0)
        vis = (norm * 255.0).astype(np.uint8)
        vis_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
        return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

    def _habitat_to_odom(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, 3)
        aligned = self.cood_align_re(
            pts,
            T=np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]),
        )
        return np.asarray(self.world_coordinate(aligned)["position"], dtype=np.float64)

    def _reset_map_pose_session(self, batch_size: int) -> None:
        self._map_session_abs_poses = [[] for _ in range(batch_size)]

    def _clear_fusion_grid(self, sg_map_global, map_config: dict) -> None:
        labels = map_config["spatial_labels"]
        obj_labels = map_config["object_labels"]
        sg_map_global.occupancy_grid.fill_(1.0 / labels)
        sg_map_global.semantic_grid.fill_(1.0 / obj_labels)

    def _habitat_agent_state(self, habitat_pos, transformed_pose: dict) -> dict:
        """Build habitat agent_state using the full aligned orientation quaternion."""
        ori = transformed_pose["orientation"]
        rotation = np.quaternion(
            float(ori["w"]),
            float(ori["x"]),
            float(ori["y"]),
            float(ori["z"]),
        )
        return {
            "position": np.asarray(habitat_pos, dtype=np.float64),
            "rotation": rotation,
        }

    def _record_map_fusion_pose(self, batch_idx, abs_poses, agent_pose, habitat_pos, map_config):
        """Keep abs_poses[0] aligned with the fixed ROS / fusion anchor."""
        pose = (float(agent_pose[0]), float(agent_pose[1]), float(agent_pose[2]))
        if self._occ_georef.anchor is None:
            self._occ_georef.start_episode(habitat_pos, pose, map_config, batch_idx=batch_idx)
            abs_poses[batch_idx] = [pose]
            if self._occ_grid_debug_enabled():
                print(f"[OccMap] start_episode sim_pose=({pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f})")
            return self._occ_georef.transformer_rel_pose(pose)
        abs_poses[batch_idx].append(pose)
        rel_raw = GlobalOccGeoref.fusion_rel_pose(abs_poses[batch_idx][-1], abs_poses[batch_idx][0])
        rel = self._occ_georef.transformer_rel_pose(pose)
        if self._occ_grid_debug_enabled():
            print(
                "[OccMap] "
                f"step_pose=({pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f}) "
                f"rel_raw=({rel_raw[0]:.3f},{rel_raw[1]:.3f},{rel_raw[2]:.3f}) "
                f"rel_deg={math.degrees(rel_raw[2]):.1f} "
                f"transform_deg={math.degrees(rel[2]):.1f}"
            )
        return rel

    def _odom_to_location(self, odom_dict: dict) -> dict:
        # 只取你 transform_pose 需要的字段
        pos = odom_dict.get("position", {})
        ori = odom_dict.get("orientation", {})
        return {
            "frame_id": str(odom_dict.get("frame_id", "odom")),
            "position": {
                "x": float(pos.get("x", 0.0)),
                "y": float(pos.get("y", 0.0)),
                "z": float(pos.get("z", 0.0)),
            },
            "orientation": {
                "x": float(ori.get("x", 0.0)),
                "y": float(ori.get("y", 0.0)),
                "z": float(ori.get("z", 0.0)),
                "w": float(ori.get("w", 1.0)),
            }
        }

    # ---------- rollout side wait/response ----------

    def _wait_for_observation_from_api(self):
        """
        rollout 内部调用:
        等待 /process 写入最新观测
        """
        self._obs_event.wait()
        self._obs_event.clear()

        with self._obs_lock:
            obs = self._latest_obs

        if obs is None:
            raise RuntimeError("Observation event set but no obs payload found.")

        # 转 torch / numpy
        img = torch.as_tensor(obs["rgb_np"])  # H W 3, uint8
        depth = obs["depth_np"]               # H W, float32
        location = obs["location"]
        timestamp = obs["timestamp"]

        instruction = obs.get("instruction")
        return img, depth, location, timestamp, instruction

    def _encode_instruction_embeds(self, instruction: str):
        all_txt_ids = self.tokenizer(instruction)['input_ids']
        all_txt_ids = torch.tensor([all_txt_ids])
        instr_pad_id = 1 if self.config['MODEL']['task_type'] == 'rxr' else 0
        all_txt_masks = (all_txt_ids != instr_pad_id)
        all_txt_embeds = self.policy.net(
            mode='language',
            txt_ids=all_txt_ids,
            txt_masks=all_txt_masks,
        )
        return all_txt_ids, all_txt_masks, all_txt_embeds

    def _reuse_spatial_memory(self) -> bool:
        return self.config.get("DEPLOYMENT", {}).get("reuse_spatial_memory", True)

    def _skip_observe_when_reusing(self) -> bool:
        return self.config.get("DEPLOYMENT", {}).get("skip_observe_when_reusing", True)

    def _save_step_viz(self) -> bool:
        return self.config.get("DEPLOYMENT", {}).get("save_step_viz", False)

    def _save_detailed_viz(self) -> bool:
        return self.config.get("DEPLOYMENT", {}).get("save_detailed_viz", False)

    def _reset_task_graph(self, batch_size):
        have_real_pos = False
        ghost_aug = 0
        self.gmaps = [
            GraphMap(
                have_real_pos,
                self.config['IL']['loc_noise'],
                self.config['MODEL']['merge_ghost'],
                ghost_aug,
            )
            for _ in range(batch_size)
        ]
        self.prev_vp = [None] * batch_size
        self.prev_ghost = [None] * batch_size
        self.prev_ghost_emb = [None] * batch_size
        self.subgoal = None
        self.world_subgoal = None

    def _reset_spatial_memory(self, policy_net, batch_size):
        self.T_first = None
        self._spatial_memory_initialized = False
        policy_net.vln_bert.feature_fields.reset(batch_size)

    def _reset_navigation_state(self, policy_net, batch_size):
        self._reset_task_graph(batch_size)
        self._reset_spatial_memory(policy_net, batch_size)

    def _initial_observe_count(self) -> int:
        if (
            self._reuse_spatial_memory()
            and self._skip_observe_when_reusing()
            and getattr(self, "_spatial_memory_initialized", False)
        ):
            return 9
        return 0

    def _restart_navigation_step(self, batch_size):
        """Reset per-step buffers when a new instruction starts mid-rollout."""
        return {
            "abs_poses": [[] for _ in range(batch_size)],
            "positions": [None for _ in range(batch_size)],
            "headings": [None for _ in range(batch_size)],
            "observations": [{} for _ in range(batch_size)],
        }

    def _try_update_instruction(self, instruction: str, policy_net, batch_size) -> bool:
        instruction = instruction.strip()
        if not instruction:
            return False
        if instruction == getattr(self, "_current_instruction", ""):
            return False

        print(f"[Instruction] Updated: {instruction}")
        self._current_instruction = instruction
        self._all_txt_ids, self._all_txt_masks, self._all_txt_embeds = (
            self._encode_instruction_embeds(instruction)
        )
        self._reset_map_pose_session(batch_size)
        if self._reuse_spatial_memory():
            self._reset_task_graph(batch_size)
            if getattr(self, "_occ_georef", None) is not None:
                self._occ_georef.reset()
            print("[Spatial] Reusing SemanticGrid and feature fields for new instruction.")
        else:
            self._reset_navigation_state(policy_net, batch_size)
        return True

    def _finish_episode(self, policy_net, batch_size):
        print("[Episode] Task finished. Waiting for next instruction...")
        self._current_instruction = ""
        self._all_txt_ids = None
        self._all_txt_masks = None
        self._all_txt_embeds = None
        if not self._reuse_spatial_memory():
            self._reset_spatial_memory(policy_net, batch_size)
        else:
            print("[Spatial] Keeping environment map for the next instruction.")

    def _publish_subgoal_response(self, subgoal: Any, status: str, timestamp: Optional[str] = None):
        """
        在 rollout 的注释位置调用:
        - 更新缓存
        - 若 /process 正在等待，则立刻唤醒并返回
        """
        payload = {
            "timestamp": timestamp,
            "status": status,
            "subgoal": subgoal,
        }
        if getattr(self, "_latest_depth_debug", None) is not None:
            payload["depth_debug"] = deepcopy(self._latest_depth_debug)
        if getattr(self, "_latest_occupancy_grid", None) is not None:
            payload["occupancy_grid"] = deepcopy(self._latest_occupancy_grid)

        # cache
        with self._subgoal_lock:
            self._latest_subgoal = deepcopy(payload)

        # reply to pending /process
        with self._resp_lock:
            if self._pending_resp_event is not None:
                # 如果没显式传 timestamp，就用当前 pending 的
                if payload["timestamp"] is None:
                    payload["timestamp"] = self._pending_timestamp
                self._pending_resp_payload = deepcopy(payload)
                self._pending_resp_event.set()
                self._comm_log(
                    f"REPLY ts={payload['timestamp']} status={status} "
                    f"subgoal={self._summarize_subgoal(subgoal)}"
                )
            elif self._comm_debug_enabled():
                self._comm_log(
                    f"REPLY skipped (no pending HTTP request) status={status}"
                )

    # ===================== FastAPI BRIDGE END =====================


    def _vp_feature_variable(self, obs):
        batch_rgb_fts, batch_loc_fts = [], []
        batch_nav_types, batch_view_lens = [], []

        for i in range(self.batch_size):
            rgb_fts, loc_fts , nav_types = [], [], []
            cand_idxes = np.zeros(12, dtype=np.bool)
            cand_idxes[obs['cand_img_idxes'][i]] = True
            # cand
            rgb_fts.append(obs['cand_rgb'][i])
            loc_fts.append(obs['cand_angle_fts'][i])
            nav_types += [1] * len(obs['cand_angles'][i])
            # non-cand
            rgb_fts.append(obs['pano_rgb'][i][~cand_idxes])
            loc_fts.append(obs['pano_angle_fts'][~cand_idxes])
            nav_types += [0] * (12-np.sum(cand_idxes))
            
            batch_rgb_fts.append(torch.cat(rgb_fts, dim=0))
            batch_loc_fts.append(torch.cat(loc_fts, dim=0))
            batch_nav_types.append(torch.LongTensor(nav_types))
            batch_view_lens.append(len(nav_types))
        # collate
        batch_rgb_fts = pad_tensors_wgrad(batch_rgb_fts)
        batch_loc_fts = pad_tensors_wgrad(batch_loc_fts).cuda()
        batch_nav_types = pad_sequence(batch_nav_types, batch_first=True).cuda()
        batch_view_lens = torch.LongTensor(batch_view_lens).cuda()

        return {
            'rgb_fts': batch_rgb_fts, 'loc_fts': batch_loc_fts,
            'nav_types': batch_nav_types, 'view_lens': batch_view_lens,
        }


    def _nav_gmap_variable(self, cur_vp, cur_pos, cur_ori):
        batch_gmap_vp_ids, batch_gmap_step_ids, batch_gmap_lens = [], [], []
        batch_gmap_img_fts, batch_gmap_pos_fts = [], []
        batch_gmap_pair_dists, batch_gmap_visited_masks = [], []
        batch_no_vp_left = []

        for i, gmap in enumerate(self.gmaps):
            node_vp_ids = list(gmap.node_pos.keys())
            ghost_vp_ids = list(gmap.ghost_pos.keys())
            if len(ghost_vp_ids) == 0:
                batch_no_vp_left.append(True)
            else:
                batch_no_vp_left.append(False)

            gmap_vp_ids = [None] + node_vp_ids + ghost_vp_ids
            gmap_step_ids = [0] + [gmap.node_stepId[vp] for vp in node_vp_ids] + [0]*len(ghost_vp_ids)
            gmap_visited_masks = [0] + [1] * len(node_vp_ids) + [0] * len(ghost_vp_ids)

            gmap_img_fts = [gmap.get_node_embeds(vp) for vp in node_vp_ids] + \
                           [gmap.get_node_embeds(vp) for vp in ghost_vp_ids]
            gmap_img_fts = torch.stack(
                [torch.zeros_like(gmap_img_fts[0])] + gmap_img_fts, dim=0
            )

            gmap_pos_fts = gmap.get_pos_fts(
                cur_vp[i], cur_pos[i], cur_ori[i], gmap_vp_ids
            )
            gmap_pair_dists = np.zeros((len(gmap_vp_ids), len(gmap_vp_ids)), dtype=np.float32)
            for j in range(1, len(gmap_vp_ids)):
                for k in range(j+1, len(gmap_vp_ids)):
                    vp1 = gmap_vp_ids[j]
                    vp2 = gmap_vp_ids[k]
                    if not vp1.startswith('g') and not vp2.startswith('g'):
                        dist = gmap.shortest_dist[vp1][vp2]
                    elif not vp1.startswith('g') and vp2.startswith('g'):
                        front_dis2, front_vp2 = gmap.front_to_ghost_dist(vp2)
                        dist = gmap.shortest_dist[vp1][front_vp2] + front_dis2
                    elif vp1.startswith('g') and vp2.startswith('g'):
                        front_dis1, front_vp1 = gmap.front_to_ghost_dist(vp1)
                        front_dis2, front_vp2 = gmap.front_to_ghost_dist(vp2)
                        dist = front_dis1 + gmap.shortest_dist[front_vp1][front_vp2] + front_dis2
                    else:
                        raise NotImplementedError
                    gmap_pair_dists[j, k] = gmap_pair_dists[k, j] = dist / MAX_DIST
            
            batch_gmap_vp_ids.append(gmap_vp_ids)
            batch_gmap_step_ids.append(torch.LongTensor(gmap_step_ids))
            batch_gmap_lens.append(len(gmap_vp_ids))
            batch_gmap_img_fts.append(gmap_img_fts)
            batch_gmap_pos_fts.append(torch.from_numpy(gmap_pos_fts))
            batch_gmap_pair_dists.append(torch.from_numpy(gmap_pair_dists))
            batch_gmap_visited_masks.append(torch.BoolTensor(gmap_visited_masks))
        
        # collate
        batch_gmap_step_ids = pad_sequence(batch_gmap_step_ids, batch_first=True).cuda()
        batch_gmap_img_fts = pad_tensors_wgrad(batch_gmap_img_fts)
        batch_gmap_pos_fts = pad_tensors_wgrad(batch_gmap_pos_fts).cuda()
        batch_gmap_lens = torch.LongTensor(batch_gmap_lens)
        batch_gmap_masks = gen_seq_masks(batch_gmap_lens).cuda()
        batch_gmap_visited_masks = pad_sequence(batch_gmap_visited_masks, batch_first=True).cuda()

        bs = len(cur_vp)
        max_gmap_len = max(batch_gmap_lens)
        gmap_pair_dists = torch.zeros(bs, max_gmap_len, max_gmap_len).float()
        for i in range(bs):
            gmap_pair_dists[i, :batch_gmap_lens[i], :batch_gmap_lens[i]] = batch_gmap_pair_dists[i]
        gmap_pair_dists = gmap_pair_dists.cuda()

        return {
            'gmap_vp_ids': batch_gmap_vp_ids, 'gmap_step_ids': batch_gmap_step_ids,
            'gmap_img_fts': batch_gmap_img_fts, 'gmap_pos_fts': batch_gmap_pos_fts, 
            'gmap_masks': batch_gmap_masks, 'gmap_visited_masks': batch_gmap_visited_masks, 'gmap_pair_dists': gmap_pair_dists,
            'no_vp_left': batch_no_vp_left,
        }
    

    def get_MAM_variable(self, cur_vp, cur_ghost, txt_embeds, txt_masks):
        path_features = []
        local_features = []

        for i, graph in enumerate(self.gmaps):
            current_viewpoint_id = cur_vp[i]
            trajectory = graph.get_shortest_path(current_viewpoint_id)
            path_feature = [graph.Path_graph.edges[v, trajectory[i+1]]['feature'] for i, v in enumerate(trajectory[:-1])]
            path_feature = torch.stack(path_feature) \
                                if len(path_feature) > 0 \
                                else torch.zeros(0, 768, device=self.device)
            path_features.append(path_feature)

            local_feature = [graph.get_ghost_front_edges(v, current_viewpoint_id) for v in cur_ghost[i]]
            local_feature = torch.stack(local_feature) \
                                if len(local_feature) > 0 \
                                else torch.zeros(0, 768, device=self.device)
            local_features.append(local_feature)
        
        path_lengths = [f.shape[0] for f in path_features]
        path_padding_mask = length_to_mask(path_lengths, device=self.device)
        path_features = pad_sequence(path_features, batch_first=True)

        local_lengths = [f.shape[0] for f in local_features]
        local_padding_mask = length_to_mask(local_lengths, device=self.device)
        local_features = pad_sequence(local_features, batch_first=True)

        return {
            'path_features': path_features, 'path_padding_mask':path_padding_mask, 
            'local_features': local_features, 'local_padding_mask': local_padding_mask,
            'txt_embeds': txt_embeds, 'txt_masks': ~txt_masks
        }
    
    def get_CCM_variable(self, cur_path_vp):
        score_batch = []
        unvisited_batch = []
        batch_gmap_visited_masks = []
        for i, graph in enumerate(self.gmaps):
            node_vp_ids = list(graph.node_pos.keys())
            ghost_vp_ids = list(graph.ghost_pos.keys())
            current_viewpoint_id = cur_path_vp[i]
            unvisited_or_current = [current_viewpoint_id] + node_vp_ids + ghost_vp_ids
            unvisited_batch.append(unvisited_or_current)

            gmap_visited_masks = [0] + [1] * len(node_vp_ids) + [0] * len(ghost_vp_ids)

            # score = [graph.get_path_embeds(v) for v in unvisited_or_current]
            score = []
            for v in unvisited_or_current:
                score.append(graph.get_path_embeds(v))
            score = torch.stack(score)  # (N,)
            score_batch.append(score)

            batch_gmap_visited_masks.append(torch.BoolTensor(gmap_visited_masks))
    
        batch_gmap_visited_masks = pad_sequence(batch_gmap_visited_masks, batch_first=True).cuda()
        lengths = [s.shape[0] for s in score_batch]
        padding_mask = length_to_mask(lengths, device=self.device)
        visited_mask = batch_gmap_visited_masks
        score_batch = pad_sequence(score_batch, batch_first=True)  # (B, N)
        return {'unvisited_or_current': unvisited_batch, 
                'path_feature': score_batch, 
                'padding_mask': padding_mask, 
                "visited_mask": visited_mask}


    
    def first_frame_coordinate(self, pose_data):
        import quaternion
        q = np.quaternion(pose_data['orientation']['w'], pose_data['orientation']['x'], 
                          pose_data['orientation']['y'], pose_data['orientation']['z'])
        rotation_matrix = quaternion.as_rotation_matrix(q)
        T = np.eye(4)
        T[0:3, 0:3] = rotation_matrix
        T[0:3, 3] = [pose_data['position']['x'], pose_data['position']['y'], pose_data['position']['z']]

        T_rel = None

        if self.T_first is None:
            self.T_first = T
            T_rel = np.eye(4)
            self.position_first = np.array([pose_data['position']['x'], pose_data['position']['y'], pose_data['position']['z']])
            self.orientation_first = [pose_data['orientation']['x'],pose_data['orientation']['y'], pose_data['orientation']['z'],pose_data['orientation']['w'],]
        else:
            T_rel = np.linalg.inv(self.T_first) @ T
        
        q = quaternion.from_rotation_matrix(T_rel[:3, :3])
        transformed_data = {
            'position': {
                'x': T_rel[0, 3],
                'y': T_rel[1, 3],
                'z': T_rel[2, 3]
            },
            'orientation': {
                'x': q.x,
                'y': q.y,
                'z': q.z,
                'w': q.w
            }
        }
        return transformed_data
    

    def cood_align(self, pose_data, T=np.array([[0, -1, 0],[0, 0, 1],[-1, 0, 0]])):
        # --- 处理位置 (Position) ---
        original_pos = np.array([
            pose_data['position']['x'],
            pose_data['position']['y'],
            pose_data['position']['z']
        ])
        # 矩阵乘法: P_new = T * P_old
        new_pos = T @ original_pos
        # --- 处理姿态 (Orientation) ---
        original_quat = [
            pose_data['orientation']['x'],
            pose_data['orientation']['y'],
            pose_data['orientation']['z'],
            pose_data['orientation']['w']
        ]

        # 欧拉角
        r_old = R.from_quat(original_quat)
        euler_old = r_old.as_euler('xyz', degrees=False)
        # 转轴位置变换即可 按照T矩阵变换
        euler_new = np.zeros(3)
        euler_new[0] = euler_old[1]
        euler_new[1] = euler_old[2]
        euler_new[2] = euler_old[0]

        r_new = R.from_euler('xyz', euler_new, degrees=False)
        new_quat = r_new.as_quat() # 返回格式为 [x, y, z, w]


        # # 将四元数转换为旋转矩阵 R_old
        # r_old = R.from_quat(original_quat)
        # matrix_old = r_old.as_matrix()
        # # 应用变换: R_new = T * R_old
        # # 物理含义: 先把物体转成原来的姿态，然后再把整个坐标系按 T 变换
        # matrix_new = T @ matrix_old
        # # 将新矩阵转换回四元数
        # r_new = R.from_matrix(matrix_new)
        # new_quat = r_new.as_quat() # 返回格式为 [x, y, z, w]

        # --- 组装结果 ---
        transformed_data = {
            'position': {
                'x': new_pos[0],
                'y': new_pos[1],
                'z': new_pos[2]
            },
            'orientation': {
                'x': new_quat[0],
                'y': new_quat[1],
                'z': new_quat[2],
                'w': new_quat[3]
            }
        }
        
        return transformed_data
    
    def transform_pose(self, pose_data):
        transformed_data = self.first_frame_coordinate(pose_data)
        transformed_data = self.cood_align(transformed_data)
        head_vector = self.calculate_head_vec(transformed_data['orientation'])
        # print(head_vector)
        return transformed_data, head_vector
    
    def world_coordinate(self, position):
        import quaternion
        
        r_wl = R.from_quat(self.orientation_first)
        
        t_wl = self.position_first

        # p_B = R_BA * p_A + t_BA
        p_B = r_wl.apply(position) + t_wl

        transformed_data = {
            'position': p_B.tolist()
        }
        return transformed_data
    
    def cood_align_re(self, original_pos, T=np.array([[ 0,  0, -1],[-1,  0,  0],[ 0,  1,  0]])):
        # 矩阵乘法: P_new = T * P_old
        new_pos = T @ original_pos.transpose()

        return new_pos.transpose()
    
    
    
    def pack_action(self, cpos, gpos):
        pose_data = np.array([[cpos[0], cpos[1], cpos[2]], [gpos[0], gpos[1], gpos[2]]])
        transformed_data = self.cood_align_re(pose_data, T=np.array([[ 0,  0, -1],[-1,  0,  0],[ 0,  1,  0]]))
        print(f"first frame path coordinate: {transformed_data}")
        transformed_data = self.world_coordinate(transformed_data)
        print(f"world path coordinate: {transformed_data} \n")
        return transformed_data


    def quaternion_rotate_vector(self, quat: np.quaternion, v: np.array) -> np.array:
        r"""Rotates a vector by a quaternion
        Args:
            quaternion: The quaternion to rotate by
            v: The vector to rotate
        Returns:
            np.array: The rotated vector
        """
        vq = np.quaternion(0, 0, 0, 0)
        vq.imag = v
        return (quat * vq * quat.inverse()).imag
    
    def cartesian_to_polar(self, x, y):
        rho = np.sqrt(x ** 2 + y ** 2)
        phi = np.arctan2(y, x)
        return rho, phi

    def calculate_head_vec(self, orientation):
        # 四元数到旋转矩阵
        quat = np.quaternion(orientation['w'], orientation['x'], orientation['y'], orientation['z'])
        heading_vector = self.quaternion_rotate_vector(
            quat.inverse(), np.array([0, 0, -1])
        )
        heading = self.cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
        return heading  # 单位化
    

    def calculate_distance_xy(self, pos1, pos2):
        # pos1 and pos2 are np.array with shape (3,)
        xy_cur = np.array([pos1[0], pos1[1]])
        xy_tar = np.array([pos2[0], pos2[1]])
        return np.linalg.norm(xy_cur - xy_tar)
    

    def _send_rotate_observation_subgoal(self, cur_pos, observe_environment, timestamp):
        """
        observation_env < 9 时：
        每步向左旋转 45°，仅发送坐标（不依赖真实位移）
        """

        # 初始参数
        init_y = 0.33
        radius = math.sqrt(2.0)

        # env=1 -> 45°
        angle_deg = observe_environment * 45.0
        angle_rad = math.radians(angle_deg)

        # 左旋（逆时针），z 向后为负
        x = -math.sin(angle_rad) * radius
        z = -math.cos(angle_rad) * radius
        y = init_y

        target_pos = np.array([x, y, z])

        print(
            f"[Observation Rotate] env={observe_environment}, "
            f"angle={angle_deg:.1f}°, send pos={target_pos.tolist()}"
        )

        # 构造 subgoal（起点终点一样即可，前端不考虑位移）
        subgoal = self.pack_action(
            cpos=cur_pos,
            gpos=target_pos
        )

        # 发送给前端
        self._publish_subgoal_response(
            subgoal=subgoal,
            status="observe_rotate",
            timestamp=timestamp
        )

    


    def rollout(self, mode, instruction):
        self._current_instruction = (instruction or "").strip()
        if self._current_instruction:
            self._all_txt_ids, self._all_txt_masks, self._all_txt_embeds = (
                self._encode_instruction_embeds(self._current_instruction)
            )
        else:
            self._all_txt_ids = None
            self._all_txt_masks = None
            self._all_txt_embeds = None

        total_actions = 0.
        not_done_index = list(range(self.batch_size))

        ##############
        loss = 0.
        total_actions = 0.

        camera_cfg = self.config.get("CAMERA", {})
        fx = float(camera_cfg.get("fx", 606.53))
        fy = float(camera_cfg.get("fy", 321.41))
        W = int(camera_cfg.get("width", 640))
        H = int(camera_cfg.get("height", 480))
        print(f"[Camera] fx={fx}, fy={fy}, size={W}x{H}")

        # 动态计算真实 FOV
        hfov = 2 * np.arctan(W / (2 * fx))
        vfov = 2 * np.arctan(H / (2 * fy))

        map_config={'hfov':hfov,'vfov':vfov,'global_dim':(512,512),'grid_dim':(192,192),'heatmap_size':192,'cell_size':0.05,'img_segm_size':(128,128),'spatial_labels':3,'object_labels':27,'img_size':[256,256],'occupancy_height_thresh':-1.0,'norm_depth':True}
        # 3d info
        xs, ys = torch.tensor(np.array(np.meshgrid(np.linspace(-1,1,map_config['img_size'][0]), np.linspace(1,-1,map_config['img_size'][1]))), device=self.device)

        xs = xs.reshape(1,map_config['img_size'][0],map_config['img_size'][1])
        ys = ys.reshape(1,map_config['img_size'][0],map_config['img_size'][1])
        K = np.array([
            [1 / np.tan(map_config['hfov'] / 2.), 0., 0., 0.],
            [0., 1 / np.tan(map_config['vfov'] / 2.), 0., 0.],
            [0., 0.,  1, 0],
            [0., 0., 0, 1]])
        inv_K = torch.tensor(np.linalg.inv(K), device=self.device)

        policy_net = self.policy.net
        if hasattr(self.policy.net, 'module'):
            policy_net = self.policy.net.module

        batch_size = self.batch_size
        wait_for_move = None
        collision_distance = 5.

        self._spatial_memory_initialized = False
        sg_map_global = None
        self._latest_occupancy_grid = None
        self._latest_depth_debug = None
        self._occ_georef = GlobalOccGeoref(
            self._habitat_to_odom,
            debug=self._occ_grid_debug_enabled(),
        )
        self._map_session_abs_poses = [[] for _ in range(self.batch_size)]
        self._current_odom_frame = "odom"

        while True:
            if not self._reuse_spatial_memory() or sg_map_global is None:
                sg_map_global = SemanticGrid(
                    self.batch_size,
                    map_config['global_dim'],
                    map_config['heatmap_size'],
                    map_config['cell_size'],
                    spatial_labels=map_config['spatial_labels'],
                    object_labels=map_config['object_labels'],
                )
                self._occ_georef.reset()
                self._reset_map_pose_session(self.batch_size)
                if not self._reuse_spatial_memory():
                    self._spatial_memory_initialized = False

            self._reset_task_graph(batch_size)
            prev_vp = self.prev_vp
            prev_ghost = self.prev_ghost
            prev_ghost_emb = self.prev_ghost_emb

            abs_poses = self._map_session_abs_poses
            positions = [None for b in range(self.batch_size)]
            headings = [None for b in range(self.batch_size)]
            habitat_transformed = [None for b in range(self.batch_size)]
            observations = [{} for b in range(self.batch_size)]
            observe_environment = self._initial_observe_count()

            if not self._reuse_spatial_memory():
                self.T_first = None

            stepk = 0
            while stepk < self.max_len:
                # agent's current position and heading
                observe_environment += 1
                cur_location_world = None
                skip_planning_step = False
                for ob_i in range(batch_size):
                
                    # FastAPI for receiving rgb, depth, location, instruction
                    img, depth, location, ts, req_instruction = self._wait_for_observation_from_api()

                    if req_instruction and req_instruction.strip():
                        if self._try_update_instruction(req_instruction, policy_net, batch_size):
                            observe_environment = self._initial_observe_count()
                            prev_vp = self.prev_vp
                            prev_ghost = self.prev_ghost
                            prev_ghost_emb = self.prev_ghost_emb
                            step_buffers = self._restart_navigation_step(batch_size)
                            positions = step_buffers["positions"]
                            headings = step_buffers["headings"]
                            habitat_transformed = [None for b in range(batch_size)]
                            observations = step_buffers["observations"]
                            stepk = 0

                    if not self._current_instruction:
                        self._publish_subgoal_response(
                            subgoal={"position": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
                            status="waiting_instruction",
                            timestamp=ts,
                        )
                        skip_planning_step = True
                        break

                    print(f"Current world coordinate: {location['position']}")
                    cur_location_world=np.array([location['position']['x'], location['position']['y'], location['position']['z']])
                    self._current_odom_frame = location.get("frame_id", "odom")

                    raw_depth = np.array(depth, dtype=np.float32)
                    depth = self._depth_to_meters(raw_depth)
                    self._latest_depth_debug = self._compute_depth_stats(raw_depth, depth)
                    if self._comm_debug_enabled() or self._save_step_viz():
                        d = self._latest_depth_debug
                        print(
                            "[Depth] "
                            f"unit={d['unit']} raw=[{d['raw_min']:.1f},{d['raw_max']:.1f}] "
                            f"m=[{d['m_min']:.2f},{d['m_max']:.2f}] "
                            f"median={d['m_median']:.2f}m valid={d['valid_ratio']*100:.1f}%"
                        )
                    depth = torch.tensor(depth)

                    pos, head_vec = self.transform_pose(location)
                    habitat_transformed[ob_i] = pos
                    positions[ob_i] = np.array([pos['position']['x'], 0.33 ,pos['position']['z']]) # Robot height 0.88m
                    headings[ob_i] = (2*math.pi+head_vec)%(2*math.pi)

                    observations[ob_i]['rgb'] = F.interpolate(img.unsqueeze(0).permute(0,3,1,2), size=map_config['img_size'], mode='nearest').permute(0,2,3,1).squeeze(0)
                    observations[ob_i]['depth'] =  F.interpolate(depth.unsqueeze(0).unsqueeze(0), size=map_config['img_size'], mode='nearest').squeeze(0).squeeze(0)
                    collision_distance = self._nearest_valid_depth(depth, default=collision_distance)

                    if stepk == 0:
                        policy_net.vln_bert.feature_fields.initialize_camera_setting(hfov=hfov, vfov=vfov)
                        if not self._spatial_memory_initialized:
                            policy_net.vln_bert.feature_fields.initialize_novel_view_setting(
                                hfov=hfov, vfov=vfov
                            )
                            policy_net.vln_bert.feature_fields.reset(batch_size)
                            self._spatial_memory_initialized = True
                            print("[Spatial] Initialized feature fields and semantic grid.")

                if skip_planning_step:
                    continue

                policy_net.action_step = stepk + 1
                policy_net.positions = positions
                policy_net.headings = [(heading+2*math.pi)%(2*math.pi) for heading in headings]

                with torch.no_grad():

                    batch_img = []
                    batch_depth = []
                    batch_local3D_step = []
                    batch_rel_abs_pose = []

                    for b in range(batch_size):
                
                            ##################################
                        img = observations[b]['rgb'].to(self.device)
                        depth = observations[b]['depth'].to(self.device).to(torch.float32)
                        fusion_agent_state = self._habitat_agent_state(
                            positions[b], habitat_transformed[b]
                        )
                        q1 = math.cos(headings[b]/2)
                        q2 = math.sin(headings[b]/2)
                        rotation = np.quaternion(q1,0,q2,0)
                        agent_state = {
                            'position': positions[b],
                            'rotation': rotation
                            }


                        ################
                        policy_net.positions[b] = positions[b] #!!!!!!!!!!!!!!!!!!!!
                        policy_net.headings[b] = headings[b]   #!!!!!!!!!!!!!!!!!!!!
                        ################

                        viz_img = img.cpu().numpy()
                        viz_depth = depth.cpu().numpy()
                        depth_abs = depth.unsqueeze(-1)

                        batch_img.append(img.unsqueeze(0))
                        batch_depth.append(depth_abs.unsqueeze(0))

                        local3D_step = utils.depth_to_3D(depth_abs, map_config['img_size'], xs, ys, inv_K)
                        batch_local3D_step.append(local3D_step)

                        agent_pose, y_height = utils.get_sim_location(agent_state=fusion_agent_state)
                        theta = self._occ_georef.track_heading(b, agent_pose[2])
                        agent_pose = (
                            float(agent_pose[0]),
                            float(agent_pose[1]),
                            theta,
                        )

                        if self._occ_grid_debug_enabled():
                            print(
                                "[OccMap] "
                                f"observe={observe_environment} "
                                f"heading_scalar={math.degrees(float(headings[b])):.1f}deg "
                                f"heading_sim={math.degrees(float(agent_pose[2])):.1f}deg"
                            )

                        rel_abs_pose = self._record_map_fusion_pose(
                            b,
                            abs_poses,
                            agent_pose,
                            positions[b],
                            map_config,
                        )
                        if len(abs_poses[b]) == 1 and self._reuse_spatial_memory():
                            self._clear_fusion_grid(sg_map_global, map_config)
                        _rel_abs_pose = torch.Tensor(rel_abs_pose).unsqueeze(0).to(torch.float16)
                        _rel_abs_pose = _rel_abs_pose.to(self.device)
                        batch_rel_abs_pose.append(_rel_abs_pose)

                    if batch_rel_abs_pose != []:
                        ### Run the img segmentation model to get the ground-projected semantic segmentation
                        batch_init_abs_poses = torch.tensor(
                            [[self._occ_georef._anchor_sim_pose]] * batch_size,
                            dtype=torch.float16,
                            device=self.device,
                        )
                        batch_abs_poses = batch_init_abs_poses
                        batch_rel_abs_pose = torch.cat(batch_rel_abs_pose,dim=0)

                        batch_img = torch.cat(batch_img,dim=0)
                    
                        batch_depth = torch.cat(batch_depth,dim=0)
                        depth_img = batch_depth.clone().permute(0,3,1,2)

                        depth_img = F.interpolate(depth_img, size=map_config['img_segm_size'], mode='nearest')
                        imgData = utils.preprocess_img(batch_img, cropSize=map_config['img_segm_size'], pixFormat='NCHW', normalize=True)

                        segm_batch = {'images':imgData.to(self.device).unsqueeze(1),
                                    'depth_imgs':depth_img.to(self.device).unsqueeze(1)}
                    
                        pred_ego_sseg, img_segm = utils.run_img_segm(model=self.img_segmentor, 
                                                                input_batch=segm_batch, 
                                                                object_labels=map_config['object_labels'], 
                                                                crop_size=map_config['global_dim'], 
                                                                cell_size=map_config['cell_size'],
                                                                xs=self._xs,
                                                                ys=self._ys,
                                                                inv_K=inv_K,
                                                                points2D_step=self._points2D_step)   

                    
                        # do ground-projection, update the projected map
                        ego_grid_sseg_3 = utils.est_occ_from_depth(batch_local3D_step, grid_dim=map_config['global_dim'], cell_size=map_config['cell_size'], 
                                                                                        device=self.device, occupancy_height_thresh=map_config['occupancy_height_thresh'])
                        ego_grid_sseg_3 = GlobalOccGeoref.ego_to_fusion_grid(ego_grid_sseg_3)
                        ego_sem_grid = GlobalOccGeoref.ego_to_fusion_grid(pred_ego_sseg[:, 0])

                        # Transform the ground projected egocentric grids to geocentric using relative pose
                        occup_grid_sseg = sg_map_global.spatialTransformer(grid=ego_grid_sseg_3, pose=batch_rel_abs_pose, abs_pose=batch_abs_poses)
                        semantic_grid_sseg = sg_map_global.spatialTransformer(grid=ego_sem_grid, pose=batch_rel_abs_pose, abs_pose=batch_abs_poses)

                        # step_geo_grid contains the map snapshot every time a new observation is added
                        global_step_occup_grid_sseg, global_step_segm_grid_sseg = sg_map_global.update_proj_grid_bayes(occup_grid_sseg.unsqueeze(1),semantic_grid_sseg.unsqueeze(1))

                        encoded_global_occ = self._occ_georef.encode(
                            sg_map_global.occupancy_grid,
                            map_config,
                            self._current_odom_frame,
                        )
                        if encoded_global_occ:
                            self._latest_occupancy_grid = encoded_global_occ

                    self.policy.net(
                        mode = "feature_field",
                        observations = observations,
                        in_train = False,
                    )

        

                    # transform the projected grid back to egocentric (step_ego_grid_sseg contains all preceding views at every timestep)
                    step_occup_grid_sseg = sg_map_global.rotate_map(grid=global_step_occup_grid_sseg.squeeze(1), rel_pose=batch_rel_abs_pose, abs_pose=batch_abs_poses)
                    step_segm_grid_sseg = sg_map_global.rotate_map(grid=global_step_segm_grid_sseg.squeeze(1), rel_pose=batch_rel_abs_pose, abs_pose=batch_abs_poses)

                    # Crop the grid around the agent at each timestep
                    step_occup_grid_maps = utils.crop_grid(grid=step_occup_grid_sseg, crop_size=map_config['grid_dim'])
                    step_segm_grid_maps = utils.crop_grid(grid=step_segm_grid_sseg, crop_size=map_config['grid_dim'])               

                    predicted_occup_grid_maps = self.policy.net.module.occupancy_map_predictor(
                        step_occup_grid_maps.unsqueeze(1)
                    )
                    step_segm_occup_grid_maps = torch.cat((step_segm_grid_maps,predicted_occup_grid_maps),dim=-3)
                    predicted_segm_grid_maps = self.policy.net.module.semantic_map_predictor(step_segm_occup_grid_maps.unsqueeze(1))
                    step_segm_occup_grid_maps = torch.cat((predicted_segm_grid_maps.unsqueeze(1),predicted_occup_grid_maps.unsqueeze(1)),dim=-3)
                    waypoint_grid_maps = self.policy.net.module.waypoint_predictor(step_segm_occup_grid_maps).view(batch_size,1,map_config['grid_dim'][0],map_config['grid_dim'][1]).squeeze(1)

                    save_dir = self.config['PATHS']['output_dir']
                    if self._save_step_viz():
                        os.makedirs(save_dir, exist_ok=True)
                        for b in range(self.batch_size):
                            plt.clf()
                            fig = plt.gcf()
                            fig.set_size_inches(12, 10)
                            plt.subplots_adjust(wspace=0.3, hspace=0.3)

                            plt.subplot(2, 2, 1)
                            plt.imshow(viz_img)
                            plt.title('RGB Observation')
                            plt.axis('off')

                            plt.subplot(2, 2, 2)
                            viz_depth_color = self._depth_colormap_rgb(viz_depth)
                            plt.imshow(viz_depth_color)
                            d = self._latest_depth_debug or {}
                            plt.title(
                                "Depth (m) "
                                f"[{d.get('m_min', 0):.2f}, {d.get('m_max', 0):.2f}] "
                                f"valid={d.get('valid_ratio', 0)*100:.0f}%"
                            )
                            plt.axis('off')

                            occup_image = viz_utils.get_tensor_imgSegm(predicted_occup_grid_maps, labels=3)
                            plt.subplot(2, 2, 3)
                            plt.imshow(occup_image)
                            plt.title('Occupancy map')
                            plt.axis('off')

                            semantic_image = viz_utils.get_tensor_imgSegm(predicted_segm_grid_maps, labels=27)
                            plt.subplot(2, 2, 4)
                            plt.imshow(semantic_image)
                            plt.title('Semantic map')
                            plt.axis('off')

                            file_name = f"step_{stepk:04d}_batch_{b:02d}.png"
                            save_path = os.path.join(save_dir, file_name)
                            plt.savefig(save_path, bbox_inches='tight', dpi=100)

                    for b in range(batch_size):
                        waypoint_grid_maps[b] = waypoint_grid_maps[b] - waypoint_grid_maps[b].min()

                
                    if observe_environment < 9:
                        self._send_rotate_observation_subgoal(
                            agent_state['position'],
                            observe_environment=observe_environment,
                            timestamp=ts  # 若你已有 ts，可直接传 ts
                        )
                        stepk += 1
                        continue

                
                    if self.world_subgoal is not None:
                        distance_to_subgoal = self.calculate_distance_xy(cur_location_world, self.world_subgoal)
                        if distance_to_subgoal > 0.6:
                            print(f"Step{stepk}, distance to subgoal: {distance_to_subgoal:.2f}m, skip planning.")
                            print(f"Step{stepk}, current Position:", agent_state['position'])
                            self._publish_subgoal_response(
                                subgoal=self.subgoal,
                                status="keep_subgoal",
                                timestamp=ts
                            )
                            stepk += 1
                            continue
                        else:
                            print(f"Step{stepk}, distance to subgoal: {distance_to_subgoal:.2f}m, continue planning.")


                    # waypoint_grid_maps = self.noise_filter(waypoint_grid_maps).squeeze(1)

                    x = torch.arange(0, map_config['grid_dim'][0], dtype=torch.float16).to(self.device)
                    y = torch.arange(0, map_config['grid_dim'][1], dtype=torch.float16).to(self.device)
                    yg, xg = torch.meshgrid(y,x)
                    yg = -(yg.to(self.device) -  map_config['grid_dim'][1] / 2. + 0.5)
                    xg = xg.to(self.device) -  map_config['grid_dim'][0] / 2. + 0.5

                    grid_rel_angle = torch.atan2(xg, yg)
                    grid_rel_angle = (grid_rel_angle + 2*math.pi) % (2.*math.pi)

                    predicted_waypoints = [[] for direction_idx in range(12)]

                    for direction_idx in range(12):
                        back_angle = math.radians(direction_idx * 30.- 15.) 
                        front_angle = math.radians(direction_idx * 30.+ 15.)
                        if direction_idx == 0:
                            back_angle += 2.*math.pi
                            selected_part = (back_angle <= grid_rel_angle) | (grid_rel_angle <= front_angle)
                        else:
                            selected_part = (back_angle <= grid_rel_angle) & (grid_rel_angle <= front_angle)

                        tmp_waypoint_grid_maps = waypoint_grid_maps.clone()
                        tmp_waypoint_grid_maps[:,selected_part==False] = 0.
                        max_value, max_index = tmp_waypoint_grid_maps.view(batch_size,-1).max(dim=-1)
                        max_y = torch.div(max_index, map_config['grid_dim'][0], rounding_mode='floor')
                        max_x = max_index % map_config['grid_dim'][0]

                        predicted_waypoints[direction_idx] = torch.cat([max_value.view(batch_size,1),max_x.view(batch_size,1),max_y.view(batch_size,1)],dim=-1).unsqueeze(1)

                    predicted_waypoints = torch.cat(predicted_waypoints,dim=1)

                    # merge near waypoints
                    merge_scale = 8
                    for x_merge in range(2):
                        for y_merge in range(2):
                            tmp_predicted_waypoints = predicted_waypoints[:,:,1:].to(torch.int64)  
                            if x_merge == 1:
                                tmp_predicted_waypoints[:,:,0] = tmp_predicted_waypoints[:,:,0] + merge_scale
                            if y_merge == 1:
                                tmp_predicted_waypoints[:,:,1] = tmp_predicted_waypoints[:,:,1] + merge_scale

                            tmp_predicted_waypoints = torch.div(tmp_predicted_waypoints, merge_scale*2, rounding_mode='floor').to(torch.int32)
                            for b in range(batch_size):
                                tmp_dict = {}
                                for i in range(12):
                                    # delete occupied waypoints
                                    if predicted_occup_grid_maps[b,:,predicted_waypoints[b,i,1].to(torch.int64),predicted_waypoints[b,i,2].to(torch.int64)].argmax().cpu().item() == 1: # occupied
                                        predicted_waypoints[b,i,0] = 0.

                                    key = str([tmp_predicted_waypoints[b][i][0].cpu().item(), tmp_predicted_waypoints[b][i][1].cpu().item()])
                                    if key in tmp_dict:
                                        if predicted_waypoints[b,tmp_dict[key],0] > predicted_waypoints[b,i,0]:
                                            predicted_waypoints[b,i,0] = 0.
                                        else:
                                            predicted_waypoints[b,tmp_dict[key],0] = 0.
                                    else:
                                        tmp_dict[key] = i


                    # select k waypoints
                    selected_waypoint_index = torch.topk(predicted_waypoints[:,:,0], k=3, dim=-1, largest=True)[1]
                    selected_waypoints = [0 for b in range(batch_size)]
                    batch_angle_idxes = []
                    batch_distance_idxes = []
                    for b in range(batch_size):
                        selected_waypoints[b] = predicted_waypoints[b,selected_waypoint_index[b]]
                        selected_waypoints[b] = selected_waypoints[b][selected_waypoints[b][:,0]!=0]
                        selected_waypoints[b] = selected_waypoints[b][:,1:]
                        rel_y = -(selected_waypoints[b][:,1] - map_config['grid_dim'][1]//2 + 0.5) * 0.05
                        rel_x = (selected_waypoints[b][:,0] - map_config['grid_dim'][0]//2 + 0.5) * 0.05
                        rel_angle = torch.atan2(rel_x, rel_y)

                        rel_dist = torch.sqrt(torch.square(rel_x) + torch.square(rel_y))
                        mask = (0.1 < rel_dist) & (rel_dist < 5.)
                        rel_dist = rel_dist[mask]
                        rel_angle = (rel_angle + 2*math.pi) % (2.*math.pi)
                        rel_angle = rel_angle[mask]
                        selected_waypoints[b] = selected_waypoints[b][mask]

                        # Discretization
                        angle_idx = torch.div((rel_angle+(math.pi/120)), (math.pi/60), rounding_mode='floor').to(torch.int32)
                        distance_idx = torch.div(rel_dist+0.25/2., 0.25, rounding_mode='floor').to(torch.int32) 

                        batch_angle_idxes.append(angle_idx)
                        batch_distance_idxes.append(distance_idx)


                    if self._save_detailed_viz():
                        os.makedirs(save_dir, exist_ok=True)
                        for b in range(batch_size):
                            plt.cla()
                            plt.imshow(waypoint_grid_maps[b].cpu().numpy())
                            fig = plt.gcf()
                            plt.margins(0, 0)
                            fig.savefig(
                                os.path.join(save_dir, f"heatmap_{stepk}.png"),
                                dpi=500,
                                bbox_inches='tight',
                            )

                            save_img_dir = os.path.join(save_dir, f"predicted_occup_{stepk}_")
                            viz_utils.write_tensor_imgSegm(
                                predicted_occup_grid_maps, save_img_dir, name="img_segm", t=stepk, labels=3
                            )

                            save_img_dir = os.path.join(save_dir, f"predicted_semantic_{stepk}_")
                            viz_utils.write_tensor_imgSegm(
                                predicted_segm_grid_maps, save_img_dir, name="img_segm", t=stepk, labels=27
                            )

                            save_img_dir = os.path.join(save_dir, f"occup_{stepk}_")
                            viz_utils.write_tensor_imgSegm(
                                step_occup_grid_maps, save_img_dir, name="img_segm", t=stepk, labels=3
                            )

                            save_img_dir = os.path.join(save_dir, f"semantic_{stepk}_")
                            viz_utils.write_tensor_imgSegm(
                                step_segm_grid_maps, save_img_dir, name="img_segm", t=stepk, labels=27
                            )

                            save_img_dir = os.path.join(save_dir, f"segm{stepk}_")
                            viz_utils.write_tensor_imgSegm(
                                img_segm, save_img_dir, name="img_segm", t=stepk, labels=27
                            )

                            Image.fromarray(viz_img).save(os.path.join(save_dir, f"img_{stepk}.png"))
                            Image.fromarray(self._depth_colormap_rgb(viz_depth)).save(
                                os.path.join(save_dir, f"depth_{stepk}.png")
                            )

                            save_img_dir = os.path.join(save_dir, f"predicted_cwp_{stepk}_")
                            viz_utils.write_tensor_imgSegm(
                                predicted_segm_grid_maps,
                                save_img_dir,
                                name="img_segm",
                                t=stepk,
                                labels=27,
                                waypoints=selected_waypoints[b].cpu().to(torch.int64).numpy().tolist(),
                            )

                
                    # cand waypoint representation, need to be freezed
                    wp_outputs = self.policy.net(
                        mode = "semantic_map_for_waypoint",
                        batch_angle_idxes = batch_angle_idxes,
                        batch_distance_idxes = batch_distance_idxes,
                        observations = observations,
                        in_train = False,
                    )
                    
                ###############################
                
                # pano encoder
                vp_inputs = self._vp_feature_variable(wp_outputs)
                vp_inputs.update({
                    'mode': 'panorama',
                })
                pano_embeds, pano_masks = self.policy.net(**vp_inputs)
                avg_pano_embeds = torch.sum(pano_embeds * pano_masks.unsqueeze(2), 1) / \
                                    torch.sum(pano_masks, 1, keepdim=True)

                # get vp_id, vp_pos of cur_node and cand_node
                cur_pos, cur_ori = positions, headings
                cur_vp, cand_vp, cand_pos = [], [], []
                for i in range(self.batch_size):
                    cur_vp_i, cand_vp_i, cand_pos_i = self.gmaps[i].identify_node(
                        cur_pos[i], cur_ori[i], wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i]
                    )
                    cur_vp.append(cur_vp_i)
                    cand_vp.append(cand_vp_i)
                    cand_pos.append(cand_pos_i)


                cur_path_ghost = []
                for i in range(self.batch_size):
                    cur_embeds = avg_pano_embeds[i]
                    cand_embeds = pano_embeds[i][vp_inputs['nav_types'][i]==1]
                    ghost_set = self.gmaps[i].update_graph(prev_vp[i], prev_ghost[i], prev_ghost_emb[i], stepk+1,
                                                cur_vp[i], cur_pos[i], cur_embeds,
                                                cand_vp[i], cand_pos[i], cand_embeds,)
                    cur_path_ghost.append(ghost_set)

                total_actions += self.batch_size
                txt_masks = self._all_txt_masks[not_done_index]
                txt_embeds = self._all_txt_embeds[not_done_index]
                
                MAM_inputs = self.get_MAM_variable(cur_vp, cur_path_ghost, txt_embeds, txt_masks)
                MAM_inputs.update({
                    'mode': 'MAM'
                })
                path_tokens = self.policy.net(**MAM_inputs)
                for ei in range(self.batch_size):
                    self.gmaps[ei].update_path_embeds(path_tokens[ei], cur_vp[ei], cur_path_ghost[ei])
                
                nav_inputs = self._nav_gmap_variable(cur_vp, cur_pos, cur_ori)
                nav_inputs.update({
                    'mode': 'navigation',
                    'txt_embeds': txt_embeds,
                    'txt_masks': txt_masks,
            
                })
                no_vp_left = nav_inputs.pop('no_vp_left')
                # ###################################
                # nav_inputs['predicted_bev_fts'] = wp_outputs['predicted_bev_fts']
                # ###################################
                nav_outs = self.policy.net(**nav_inputs)
                global_logits = nav_outs['global_logits']

                CCM_inputs = self.get_CCM_variable(cur_vp)
                CCM_inputs.update({
                        'mode': 'CCM',
                        'gmap_features': nav_outs['gmap_embeds'],
                        'gmap_logits': global_logits,
                        'gmap_vp_ids': nav_inputs['gmap_vp_ids'],
                        'txt_embeds': txt_embeds,
                        'txt_masks': ~txt_masks,
                    })
                path_logits, global_logits, residual_logits, final_logits = self.policy.net(**CCM_inputs)

                final_logits = final_logits

                nav_probs = F.softmax(final_logits, dim=-1)
                path_probs = F.softmax(path_logits, dim=-1)
                residual_probs = F.softmax(residual_logits, dim=-1)
                global_probs = F.softmax(global_logits, dim=-1)

                for i, gmap in enumerate(self.gmaps):
                    gmap.node_stop_scores[cur_vp[i]] = nav_probs[i, 0].data.item()
            

                a_t = final_logits.argmax(dim=-1)

                cpu_a_t = a_t.cpu().numpy()
          
                # make equiv action
                nav_episode_done = False
                for i, gmap in enumerate(self.gmaps):
                    if cpu_a_t[i] == 0 or stepk == self.max_len - 1 or no_vp_left[i]:
                        print("Stop.")

                        self.subgoal = self.pack_action(agent_state['position'],agent_state['position'])
                        # FastAPI send original Subgoal
                        self._publish_subgoal_response(
                            subgoal=self.subgoal,
                            status="stop",
                            timestamp=ts
                        )

                        print(batch_rel_abs_pose)
                        self._finish_episode(policy_net, batch_size)
                        nav_episode_done = True
                        break
                    else:
                        ghost_vp = nav_inputs['gmap_vp_ids'][i][cpu_a_t[i]]
                        ghost_pos = gmap.ghost_aug_pos[ghost_vp]
                        _, front_vp = gmap.front_to_ghost_dist(ghost_vp)

                        prev_vp[i] = front_vp
                        prev_ghost[i] = ghost_vp
                        prev_ghost_emb[i] = gmap.get_ghost_front_edges(ghost_vp, front_vp)
                        if self.config['MODEL']['consume_ghost']:
                            gmap.delete_ghost(ghost_vp)

                        print(f"Current position:{agent_state['position']}")
                        print(f"Planning Step {total_actions} Subgoal: {ghost_pos.tolist()}.")
                        self.subgoal = self.pack_action(agent_state['position'],ghost_pos)

                        self.world_subgoal = np.array(self.subgoal['position'][1])

                        # FastAPI send new Subgoal

                        self._publish_subgoal_response(
                            subgoal=self.subgoal,
                            status="new_subgoal",
                            timestamp=ts
                        )

                if nav_episode_done:
                    break
                stepk += 1

                if nav_episode_done:
                    break
                stepk += 1