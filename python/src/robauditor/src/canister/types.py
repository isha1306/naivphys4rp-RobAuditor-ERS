from dataclasses import dataclass
import numpy as np


@dataclass
class PerceivedObject:
    center: np.ndarray
    points: np.ndarray
    pixel_count: int


@dataclass
class PerceivedHole:
    name: str
    center_xy: np.ndarray
    ring_top_z: float
    radius: float
    points: np.ndarray
    pixel_count: int


@dataclass
class ArmPlan:
    name: str
    qpos_targets: list[np.ndarray]
    total_joint_travel: float
    max_position_error: float
    max_rotation_error: float