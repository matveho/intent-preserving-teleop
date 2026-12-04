"""Define robot observations, Cartesian commands and simulation settings."""


from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np

SCHEMA_VERSION = "1.2.0"
BASE_FRAME = "base_link"
NUM_ARM_JOINTS = 7  # kinova gen3 joints
DEFAULT_CONTROL_HZ = 50.0
DEFAULT_SIM_TIMESTEP = 0.002


class EpisodeStatus(str, Enum):
    """Termination and progress states shared across sim, logging, and eval."""

    RUNNING = "running"
    SUCCESS = "success"
    FAILURE_TIMEOUT = "failure_timeout"
    FAILURE_COLLISION = "failure_collision"
    FAILURE_OUT_OF_BOUNDS = "failure_out_of_bounds"
    FAILURE_JAMMED = "failure_jammed"
    FAILURE_COMM_LOSS = "failure_comm_loss"


@dataclass
class ControlLimits:
    """Physical and safety bounds matched between MuJoCo and physical Gen3."""

    control_hz: float = DEFAULT_CONTROL_HZ
    max_linear_vel: float = 0.25  # m/s
    max_angular_vel: float = 0.80  # rad/s
    max_linear_acc: float = 1.00  # m/s^2
    max_angular_acc: float = 3.00  # rad/s^2
    max_joint_vel: float = 1.20  # rad/s
    max_joint_target_error_rad: float = 0.06
    max_target_translation_error_m: float = 0.008
    max_target_rotation_error_rad: float = 0.08
    # workspace bounds in robot base frame
    workspace_min: Tuple[float, float, float] = (0.20, -0.40, 0.02)
    workspace_max: Tuple[float, float, float] = (0.75, 0.40, 0.65)
    # command delay and filtering
    latency_steps: int = 0  # delay in control steps
    lpf_alpha: float = 1.0  # 1 = no filtering
    deadband_linear: float = 0.0  # m/s
    deadband_angular: float = 0.0  # rad/s

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz


@dataclass
class SensorRealismConfig:
    """Configurable sensor quantization and noise for sim-to-real fidelity.

    Real Kinova Gen3 actuators report finite-resolution joint encoder positions
    rather than exact float64 simulation states. Enabling quantization and
    small observation noise prevents policies from overfitting to perfect
    simulator coordinates.
    """

    # 14 bit encoder resolution
    encoder_quantization_rad: Optional[float] = 2.0 * np.pi / (2**14)
    cartesian_round_decimals: Optional[int] = 4  # 0.1 mm resolution
    joint_pos_noise_std_rad: float = 0.0
    ee_pos_noise_std_m: float = 0.0


@dataclass
class DomainRandomizationConfig:
    """Per-episode randomization bounds (logged per episode for reproducibility)."""

    enabled: bool = True
    insertion_layout: str = "horizontal"
    # wall position
    wall_position: str = "right"  # left front right or back
    hole_xy_range_m: Tuple[float, float] = (0.04, 0.04)  # ± nominal position
    hole_yaw_range_rad: float = 0.25  # ± radians
    peg_start_xy_offset_m: Tuple[float, float] = (0.06, 0.06)
    peg_start_z_offset_m: Tuple[float, float] = (0.06, 0.12)
    friction_range: Tuple[float, float] = (0.25, 0.75)  # sliding friction
    clearance_mm_range: Tuple[float, float] = (3.0, 3.0)  # clearance in mm
    latency_steps_range: Tuple[int, int] = (0, 0)
    profile: str = "custom"
    peg_start_tilt_rad: float = 0.0


@dataclass
class SuccessCriteria:
    """Deterministic peg-in-hole insertion success and failure thresholds."""

    max_episode_steps: int = 1500  # 30 seconds at 50 hertz
    max_contact_force_n: float = 40.0  # collision force limit
    jam_force_threshold_n: float = 15.0  # force with near zero motion
    jam_steps_threshold: int = 50  # 1 second at 50 hertz


@dataclass
class EpisodeConfig:
    """Full configuration for one deterministic episode."""

    seed: int = 0
    control_limits: ControlLimits = field(default_factory=ControlLimits)
    sensor_realism: SensorRealismConfig = field(default_factory=SensorRealismConfig)
    domain_randomization: DomainRandomizationConfig = field(
        default_factory=DomainRandomizationConfig
    )
    success_criteria: SuccessCriteria = field(default_factory=SuccessCriteria)


@dataclass
class CartesianCommand:
    """Bounded 6-DoF Cartesian control command in ``base_link`` frame.

    Attributes
    ----------
    linear:
        3D linear velocity [vx, vy, vz] in m/s (if mode == "twist") or
        position increment [dx, dy, dz] in m (if mode == "delta_pose").
    angular:
        3D angular velocity [wx, wy, wz] in rad/s (if mode == "twist") or
        axis-angle rotation increment [rx, ry, rz] in rad (if mode == "delta_pose").
    mode:
        "twist" (recommended for shared autonomy & Kortex Gen3) or "delta_pose".
    clutch_engaged:
        When False, command is treated as zero motion (hold current pose).
    extend_workspace:
        Optional PHANToM pen-button mode: when the operator reaches the physical
        PHANToM boundary and presses the extension button, the controller keeps
        applying bounded motion along the commanded direction.
    timestamp:
        Command creation time in monotonic seconds.
    source:
        Origin of the command ("human", "policy", "shared", or "script").
    """

    linear: np.ndarray
    angular: np.ndarray
    mode: Literal["twist", "delta_pose"] = "twist"
    clutch_engaged: bool = True
    extend_workspace: bool = False
    timestamp: float = 0.0
    source: Literal["human", "policy", "shared", "script"] = "script"

    def __post_init__(self) -> None:
        self.linear = np.asarray(self.linear, dtype=np.float64).reshape(3)
        self.angular = np.asarray(self.angular, dtype=np.float64).reshape(3)

    @classmethod
    def zero(cls, timestamp: float = 0.0, source: str = "script") -> "CartesianCommand":
        return cls(
            linear=np.zeros(3, dtype=np.float64),
            angular=np.zeros(3, dtype=np.float64),
            timestamp=timestamp,
            source=source,  # type: ignore[arg-type]
        )

    def as_vector(self) -> np.ndarray:
        """Return 6-element vector [linear(3), angular(3)]."""
        return np.concatenate([self.linear, self.angular])


@dataclass
class ContactState:
    """Contact and force feedback summary for a single control step."""

    in_contact: bool = False
    num_contacts: int = 0
    peg_hole_contact: bool = False
    peg_bottom_contact: bool = False  # includes transient inside base contact
    table_collision: bool = False
    total_contact_force_n: float = 0.0
    peak_contact_force_n: float = 0.0
    wrench_ee: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    is_jammed: bool = False


@dataclass
class Observation:
    """Synchronized robot, task, contact, and optional visual observation."""

    timestamp: float
    step_index: int
    # peg tip in robot base frame
    ee_pos: np.ndarray  # xyz metres
    ee_quat: np.ndarray  # w x y z
    ee_vel_linear: np.ndarray  # xyz m/s
    ee_vel_angular: np.ndarray  # xyz rad/s
    # joint state
    joint_pos: np.ndarray  # joint angles in radians
    joint_vel: np.ndarray  # joint velocities in rad/s
    joint_torque: np.ndarray  # joint torques in newton metres
    # peg and hole in robot base frame
    peg_pos: np.ndarray  # peg tip in metres
    peg_quat: np.ndarray  # w x y z
    hole_pos: np.ndarray  # hole entry in metres
    hole_quat: np.ndarray  # w x y z
    peg_to_hole_local: np.ndarray  # dx dy and insertion depth in hole frame
    # contact state
    contact: ContactState = field(default_factory=ContactState)

    def to_flat_dict(self) -> Dict[str, Any]:
        """Serialize numeric fields for dataset logging (HDF5/NPZ/JSON)."""
        return {
            "timestamp": float(self.timestamp),
            "step_index": int(self.step_index),
            "ee_pos": self.ee_pos.tolist(),
            "ee_quat": self.ee_quat.tolist(),
            "ee_vel_linear": self.ee_vel_linear.tolist(),
            "ee_vel_angular": self.ee_vel_angular.tolist(),
            "joint_pos": self.joint_pos.tolist(),
            "joint_vel": self.joint_vel.tolist(),
            "joint_torque": self.joint_torque.tolist(),
            "peg_pos": self.peg_pos.tolist(),
            "peg_quat": self.peg_quat.tolist(),
            "hole_pos": self.hole_pos.tolist(),
            "hole_quat": self.hole_quat.tolist(),
            "peg_to_hole_local": self.peg_to_hole_local.tolist(),
            "in_contact": bool(self.contact.in_contact),
            "num_contacts": int(self.contact.num_contacts),
            "peg_hole_contact": bool(self.contact.peg_hole_contact),
            "peg_bottom_contact": bool(self.contact.peg_bottom_contact),
            "table_collision": bool(self.contact.table_collision),
            "total_contact_force_n": float(self.contact.total_contact_force_n),
            "peak_contact_force_n": float(self.contact.peak_contact_force_n),
            "wrench_ee": self.contact.wrench_ee.tolist(),
            "is_jammed": bool(self.contact.is_jammed),
        }


@dataclass
class StepResult:
    """Return object for one control step."""

    observation: Observation
    executed_twist: np.ndarray  # executed twist
    status: EpisodeStatus
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


class RobotBackend(ABC):
    """Unified interface implemented by both MuJoCo sim and physical Gen3 Kortex."""

    @abstractmethod
    def reset(
        self,
        seed: Optional[int] = None,
        config: Optional[EpisodeConfig] = None,
    ) -> Observation:
        """Reset episode deterministically from seed and return initial observation."""

    @abstractmethod
    def step(self, command: CartesianCommand) -> StepResult:
        """Execute one bounded 6-DoF Cartesian control step."""

    @abstractmethod
    def get_observation(self) -> Observation:
        """Read current synchronized observation without advancing physics."""

    @abstractmethod
    def close(self) -> None:
        """Release simulation or hardware resources cleanly."""
