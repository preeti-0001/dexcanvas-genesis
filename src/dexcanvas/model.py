"""Plain numpy data model for one trajectory. No Genesis, no pyarrow here."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Order documented in DATA_SCHEMA.md (6 floating-base + 22 finger DoF).
HAND_DOF_NAMES: tuple[str, ...] = (
    "ARTx", "ARTy", "ARTz", "ARRx", "ARRy", "ARRz",
    "j1_thumb_cmc_abd", "j1_thumb_cmc_flex", "j1_thumb_cmc_twist",
    "j1_thumb_mcp_flex", "j1_thumb_mcp_abd", "j1_thumb_ip",
    "j2_index_mcp_abd", "j2_index_mcp_flex", "j2_index_pip", "j2_index_dip",
    "j3_middle_mcp_abd", "j3_middle_mcp_flex", "j3_middle_pip", "j3_middle_dip",
    "j4_ring_mcp_abd", "j4_ring_mcp_flex", "j4_ring_pip", "j4_ring_dip",
    "j5_pinky_mcp_abd", "j5_pinky_mcp_flex", "j5_pinky_pip", "j5_pinky_dip",
)

# joint_positions_world_m[:, i] -> name (16 MANO keypoints, then 5 fingertips)
KEYPOINT_NAMES: tuple[str, ...] = (
    "palm",
    "index_mcp", "index_pip", "index_dip",
    "middle_mcp", "middle_pip", "middle_dip",
    "ring_mcp", "ring_pip", "ring_dip",
    "pinky_mcp", "pinky_pip", "pinky_dip",
    "thumb_cmc", "thumb_mcp", "thumb_ip",
    "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip",
)

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class Contacts:
    """Ragged per-frame contact records stored CSR-style (cheap to slice, cheap to pickle).

    frame_ptr[t]:frame_ptr[t+1]  -> record indices active at frame t
    point_ptr[r]:point_ptr[r+1]  -> rows of ``points`` belonging to record r
    """

    frame_ptr: np.ndarray            # [T+1] int64
    joint_name: list[str]            # [R]
    force_world: np.ndarray          # [R, 3] float32, newtons (``total_force_world_n``)
    point_ptr: np.ndarray            # [R+1] int64
    points: np.ndarray               # [P, 3] float32, metres, world frame
    point_key: str = ""              # which raw field the points were read from
    point_fields: tuple[str, ...] = field(default_factory=tuple)  # raw keys seen, for debugging

    @property
    def num_records(self) -> int:
        return len(self.joint_name)

    def records_at(self, t: int) -> range:
        return range(int(self.frame_ptr[t]), int(self.frame_ptr[t + 1]))

    def points_of(self, r: int) -> np.ndarray:
        return self.points[self.point_ptr[r]:self.point_ptr[r + 1]]

    def record_frames(self) -> np.ndarray:
        """Frame index for every record, shape [R]."""
        T = len(self.frame_ptr) - 1
        return np.repeat(np.arange(T), np.diff(self.frame_ptr))

    def point_frames(self) -> np.ndarray:
        """Frame index for every contact point, shape [P]."""
        return np.repeat(self.record_frames(), np.diff(self.point_ptr))


@dataclass
class Trajectory:
    trajectory_id: str
    action_label: str | None
    num_frames: int
    frame_rate_hz: float
    timestamps_s: np.ndarray          # [T], authoritative clock

    mano_shape: np.ndarray            # [10]
    hand_pos: np.ndarray              # [T,3]   global_position_world_m
    hand_rotvec: np.ndarray           # [T,3]   global_rotation_world_rotvec_rad
    mano_pose: np.ndarray             # [T,48]
    joint_positions: np.ndarray       # [T,21,3]
    urdf_dof: np.ndarray              # [T,28]
    urdf_dof_target: np.ndarray       # [T,28]

    object_category: str
    object_pos: np.ndarray            # [T,3]
    object_rotvec: np.ndarray         # [T,3]

    contacts: Contacts

    @property
    def duration_s(self) -> float:
        return float(self.timestamps_s[-1] - self.timestamps_s[0])
