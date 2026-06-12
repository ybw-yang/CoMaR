"""Global occupancy grid georeferencing for deployment.

Coordinate conventions (must stay consistent with ``SemanticGrid.spatialTransformer``):

* Fused tensor ``grid[row, col]`` (dim0, dim1):
  - row (+dim0) = sim forward (``dy``)
  - col (+dim1) = sim lateral (``dx``)
* Depth ego grid from ``est_occ_from_depth`` / ``discretize_coords``:
  - dim0 = camera lateral ``x`` (opposite sign to sim ``dx``)
  - dim1 = camera depth axis ``z`` (negative ``z`` = point in front of camera)
* ROS ``OccupancyGrid``:
  - ``origin`` is the odom pose of **internal** cell (0, 0) after row flip at encode time
  - ``+x`` = +col, ``+y`` = −internal row (paired with ``np.flip(data, axis=0)``)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


class GlobalOccGeoref:
    """Anchor, ROS origin, and encode for the fused global occupancy tensor."""

    def __init__(
        self,
        habitat_to_odom: Callable[[np.ndarray], np.ndarray],
        debug: bool = False,
    ):
        self._habitat_to_odom = habitat_to_odom
        self._debug = debug
        self.anchor: Optional[Dict] = None
        self.origin: Optional[Dict] = None
        self.axes: Optional[Dict] = None
        self._track_heading: Dict[int, float] = {}
        self._anchor_sim_pose: Optional[tuple] = None

    def reset(self) -> None:
        self.anchor = None
        self.origin = None
        self.axes = None
        self._track_heading.clear()
        self._anchor_sim_pose = None

    @staticmethod
    def grid_center_index(dim: int) -> float:
        """Center index used by ``discretize_coords`` and ``spatialTransformer``."""
        return (float(dim) - 1.0) / 2.0

    @staticmethod
    def ego_to_fusion_grid(grid: torch.Tensor) -> torch.Tensor:
        """Remap depth ego grid (dim0=x, dim1=z) to fusion grid (dim0=dy, dim1=dx).

        Camera forward points have negative ``z``, so dim1 increases toward the rear.
        Flip dim1 so forward maps to +row, swap axes, then flip lateral (dim1/col)
        because camera +x and sim +dx are opposite (fixes odom-y mirror in RViz).
        """
        return grid.flip(-1).transpose(-2, -1).flip(-1).contiguous()

    def track_heading(self, batch_idx: int, theta: float) -> float:
        """Continuous sim heading for fusion (unwrap π jumps in get_sim_location output)."""
        theta = float(theta)
        prev = self._track_heading.get(batch_idx)
        if prev is None:
            self._track_heading[batch_idx] = theta
            return theta
        delta = theta - prev
        while delta > math.pi:
            delta -= 2.0 * math.pi
        while delta < -math.pi:
            delta += 2.0 * math.pi
        theta = prev + delta
        self._track_heading[batch_idx] = theta
        return theta

    @staticmethod
    def fusion_rel_pose(pos2, pos1):
        """Relative sim pose; Δθ kept unwrapped for 360° observation scans."""
        x1, y1, o1 = pos1
        x2, y2, o2 = pos2
        return (float(x2 - x1), float(y2 - y1), float(o2 - o1))

    def transformer_rel_pose(self, current_sim_pose) -> tuple:
        """Rel pose fed to ``spatialTransformer`` (same frame as anchor sim pose).

        Encode/origin use anchor heading once via ``_init_origin`` (static ROS frame).
        Each frame, ``spatialTransformer`` rotates the ego grid by Δθ. With
        ``ego_to_fusion_grid`` (+row = body forward), CCW heading growth requires
        a CW image rotation → negate Δθ (matches ``rotate_map`` using ``-pose[2]``).
        """
        if self._anchor_sim_pose is None:
            raise RuntimeError("transformer_rel_pose called before start_episode")
        rel = self.fusion_rel_pose(current_sim_pose, self._anchor_sim_pose)
        return (rel[0], rel[1], -rel[2])

    def start_episode(self, habitat_pos, sim_pose, map_config: dict, batch_idx: int = 0) -> None:
        """Fix ROS origin and the sim pose that ``spatialTransformer`` uses as frame 0."""
        sim_pose = tuple(float(v) for v in sim_pose)
        self._anchor_sim_pose = sim_pose
        self._track_heading[batch_idx] = float(sim_pose[2])
        self.anchor = {
            "pos": np.asarray(habitat_pos, dtype=np.float64),
            "heading": float(sim_pose[2]),
        }
        self._init_origin(map_config)

    def encode(
        self,
        global_occup_tensor: torch.Tensor,
        map_config: dict,
        frame_id: str,
    ) -> dict:
        """Pack fused occupancy tensor as ROS ``OccupancyGrid`` message fields."""
        if self.origin is None:
            return {}

        grid = global_occup_tensor[0].argmax(dim=0).detach().cpu().numpy()
        h, w = grid.shape
        data = np.full((h, w), -1, dtype=np.int8)
        data[grid == 1] = 100
        data[grid == 2] = 0
        data = np.flip(data, axis=0).copy()

        return {
            "width": int(w),
            "height": int(h),
            "resolution": float(map_config["cell_size"]),
            "frame_id": frame_id or "odom",
            "origin": dict(self.origin),
            "data": data.flatten().tolist(),
        }

    def _cell_corner_habitat(self, row, col, anchor_pos, heading, map_config):
        h, w = map_config["global_dim"]
        res = float(map_config["cell_size"])
        row_c = self.grid_center_index(h)
        col_c = self.grid_center_index(w)
        rel_x = (float(col) - col_c) * res
        rel_y = (float(row) - row_c) * res
        o = float(heading)
        pos = np.asarray(anchor_pos, dtype=np.float64)
        d_sim_x = math.cos(o) * rel_x - math.sin(o) * rel_y
        d_sim_y = math.sin(o) * rel_x + math.cos(o) * rel_y
        return np.array([pos[0] - d_sim_y, pos[1], pos[2] - d_sim_x], dtype=np.float64)

    def _cell_odom(self, row, col, map_config):
        pos = self.anchor["pos"]
        heading = self.anchor["heading"]
        habitat = self._cell_corner_habitat(row, col, pos, heading, map_config)
        odom = self._habitat_to_odom(habitat.reshape(1, 3))[0]
        odom[2] = 0.0
        return odom

    def _ros_cell_to_odom(self, ros_row, ros_col, map_config):
        res = float(map_config["cell_size"])
        base = np.array([self.origin["x"], self.origin["y"], 0.0], dtype=np.float64)
        return base + ros_col * res * self.axes["x_axis"] + ros_row * res * self.axes["y_map"]

    def _init_origin(self, map_config: dict) -> None:
        pos = self.anchor["pos"]
        heading = self.anchor["heading"]
        h, w = map_config["global_dim"]
        res = float(map_config["cell_size"])
        row_c = self.grid_center_index(h)
        col_c = self.grid_center_index(w)

        h00 = self._cell_corner_habitat(0, 0, pos, heading, map_config)
        h01 = self._cell_corner_habitat(0, 1, pos, heading, map_config)
        h10 = self._cell_corner_habitat(1, 0, pos, heading, map_config)
        o00, o01, o10 = self._habitat_to_odom(np.stack([h00, h01, h10]))

        corner = o00.astype(np.float64)
        corner[2] = 0.0
        x_axis = o01 - o00
        y_row = o10 - o00
        x_axis[2] = 0.0
        y_row[2] = 0.0
        x_axis /= max(np.linalg.norm(x_axis), 1e-6)
        y_row /= max(np.linalg.norm(y_row), 1e-6)

        y_row_up = y_row.copy()
        corner = corner + (h - 1) * res * y_row_up
        y_map = -y_row_up
        y_map = y_map - np.dot(y_map, x_axis) * x_axis
        y_map /= max(np.linalg.norm(y_map), 1e-6)
        z_axis = np.cross(x_axis, y_map)
        z_axis /= max(np.linalg.norm(z_axis), 1e-6)
        rot_mat = np.column_stack([x_axis, y_map, z_axis])
        quat = R.from_matrix(rot_mat).as_quat()

        self.axes = {
            "x_axis": x_axis,
            "y_map": y_map,
            "y_row": y_row_up,
        }
        self.origin = {
            "x": float(corner[0]),
            "y": float(corner[1]),
            "z": 0.0,
            "qx": float(quat[0]),
            "qy": float(quat[1]),
            "qz": float(quat[2]),
            "qw": float(quat[3]),
        }

        if not self._debug:
            return

        center_direct = self._cell_odom(row_c, col_c, map_config)
        center_origin = self._ros_cell_to_odom(row_c, row_c, map_config)
        err = float(np.linalg.norm(center_direct[:2] - center_origin[:2]))
        print(
            "[OccMap] "
            f"anchor_habitat=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
            f"heading={heading:.3f} "
            f"center_direct=({center_direct[0]:.3f},{center_direct[1]:.3f}) "
            f"center_origin=({center_origin[0]:.3f},{center_origin[1]:.3f}) "
            f"align_err={err:.4f}m "
            f"x_axis=({x_axis[0]:.4f},{x_axis[1]:.4f}) "
            f"y_map=({y_map[0]:.4f},{y_map[1]:.4f})"
        )
