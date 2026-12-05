"""Map PHANToM pose changes and buttons to wall-insertion commands."""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import CartesianCommand

# device axes (-z) → (+x) (+y) → (+z) (+x) → (-y)
PHANTOM_TO_BASE = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# clockwise from above with vertical unchanged
WALL_HEADING = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
# device tip (-z) maps to peg (+z)
STYLUS_TO_PEG = np.diag([1.0, -1.0, -1.0])
ORIENTATION_BIAS = np.eye(3)
# device workspace bounds in metres
PHANTOM_MIN = np.array([-0.210, -0.110, -0.085])
PHANTOM_MAX = np.array([0.210, 0.205, 0.130])


@dataclass
class PoseSample:
    position: np.ndarray
    quaternion_xyzw: np.ndarray
    received_at: float
    ros_stamp_ns: int = 0
    buttons: dict = field(default_factory=dict)


class DeviceButtons:
    """
    Front hold repositions; double-tap changes precision without switching motion axes.
    """

    def __init__(self):
        self.states = {"front": None, "back": None}
        self.back_started = None
        self.chord = False
        self.front_started = None
        self.last_front_tap = None

    def update(self, name, pressed, now):
        old = self.states[name]
        self.states[name] = pressed
        if old == pressed:
            return []
        if all(self.states.values()):
            self.chord = True
            self.back_started = None
            self.front_started = self.last_front_tap = None
            return ["hardware_stop"]
        if self.chord:
            if not any(self.states.values()):
                self.chord = False
            return []
        if name == "front":
            actions = [("reposition", pressed)] if pressed or old is True else []
            if pressed:
                self.front_started = now
            elif self.front_started is not None:
                if now - self.front_started <= 0.25:
                    if self.last_front_tap is not None and now - self.last_front_tap <= 0.4:
                        self.last_front_tap = None
                        actions.append(80)
                    else:
                        self.last_front_tap = now
                else:
                    self.last_front_tap = None
                self.front_started = None
            return actions
        if pressed:
            self.last_front_tap = None
            self.back_started = now
        elif self.back_started is not None:
            duration = now - self.back_started
            self.back_started = None
            return [78 if duration >= 0.7 else 82]
        return []


class PoseTeleop:
    timeout = 0.2

    def __init__(self, limits):
        self.device_to_base = WALL_HEADING @ PHANTOM_TO_BASE
        self.orientation_to_base = WALL_HEADING @ ORIENTATION_BIAS @ PHANTOM_TO_BASE
        self.center = (np.array(limits.workspace_min) + limits.workspace_max) / 2
        self.span = 0.95 * (np.array(limits.workspace_max) - limits.workspace_min)
        self.translation_scale = self.span.copy()
        self.device_span = PHANTOM_MAX - PHANTOM_MIN
        self.target_position = None
        self.target_rotation = None
        self.anchor_device = None
        self.anchor_robot = None
        self.precision = False
        self.auto_precision = True
        self.current_gain = 1.0
        self.previous_device = None
        self.rotation_offset = np.eye(3)

    def reanchor(self, sample, observation, precision=None, rotation=None):
        if precision is not None:
            self.precision = precision
        self.anchor_device = sample.position.copy()
        self.anchor_robot = observation.ee_pos.copy()
        self.target_position = observation.ee_pos.copy()
        self.previous_device = sample.position.copy()
        if rotation is True:
            device = Rotation.from_quat(sample.quaternion_xyzw).as_matrix()
            mapped = self.orientation_to_base @ device @ STYLUS_TO_PEG
            self.rotation_offset = (
                mapped.T @ Rotation.from_quat(observation.ee_quat[[1, 2, 3, 0]]).as_matrix()
            )
        elif rotation is False:
            self.rotation_offset = np.eye(3)

    def command(self, sample, observation, now):
        if sample is None or not 0 <= now - sample.received_at <= self.timeout:
            return None
        if (
            not np.isfinite(np.r_[sample.position, sample.quaternion_xyzw]).all()
            or np.linalg.norm(sample.quaternion_xyzw) < 1e-6
        ):
            return None
        device = Rotation.from_quat(sample.quaternion_xyzw).as_matrix()
        current = Rotation.from_quat(observation.ee_quat[[1, 2, 3, 0]])
        if self.previous_device is None:
            self.reanchor(sample, observation)
        proximity = np.clip((0.06 + observation.peg_to_hole_local[2]) / 0.06, 0.0, 1.0)
        proximity *= np.clip(
            1.0 - np.linalg.norm(observation.peg_to_hole_local[:2]) / 0.04, 0.0, 1.0
        )
        gain = 0.2 if self.precision else (1.0 - 0.8 * proximity if self.auto_precision else 1.0)
        self.current_gain += 0.15 * (gain - self.current_gain)
        if self.precision:
            self.current_gain = min(0.2, self.current_gain)
        displacement = (sample.position - self.previous_device) / self.device_span
        self.target_position += self.current_gain * self.translation_scale * (self.device_to_base @ displacement)
        self.previous_device = sample.position.copy()
        if observation.contact.in_contact:
            error = self.target_position - observation.ee_pos
            self.target_position = observation.ee_pos + error * min(
                1.0, 0.008 / max(np.linalg.norm(error), 1e-9)
            )
        self.target_position = np.clip(
            self.target_position, self.center - self.span / 2, self.center + self.span / 2
        )
        self.target_rotation = Rotation.from_matrix(
            self.orientation_to_base @ device @ STYLUS_TO_PEG @ self.rotation_offset
        )
        return CartesianCommand(
            linear=4.0 * (self.target_position - observation.ee_pos),
            angular=4.0 * (self.target_rotation * current.inv()).as_rotvec(),
            timestamp=now,
            source="human",
        )
