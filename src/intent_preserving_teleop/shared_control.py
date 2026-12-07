"""Blend operator and ensemble commands."""

import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import CartesianCommand
from .learning import ACTEnsemble


class SharedControl:
    # load settings
    def __init__(self, root):
        root = Path(root)
        self.plan = json.loads((root / "configs/shared_autonomy.json").read_text())
        import torch
        torch.set_num_threads(4)
        self.ensemble = ACTEnsemble([root / p for p in self.plan["checkpoints"]])
        self.label = "Wall ensemble"
        self.weight = self.plan["assistance"]["initial_weight"]
        self.blending = "fixed"
        self.proximity = self.plan["assistance"]["proximity"]
        self.enabled = True
        self.fault = ""
        self.reset()

    # reset histories and the assistance ramp
    def reset(self):
        self.ensemble.reset()
        self.alpha = 0.0
        self.override_until = 0.0
        self.previous_sample = None
        self.operator_motion = np.zeros(6)
        self.telemetry = dict(enabled=self.enabled, weight=self.weight, alpha=0.0,
                              blending=self.blending, target_weight=0.0, distance_m=None,
                              reason="ready", policy_action=[0.0] * 6,
                              uncertainty=None, inference_ms=0.0)

    # pause assistance
    def suspend(self, reason):
        self.reset()
        self.telemetry.update(reason=self.fault or reason, fault=self.fault)

    # save episode metadata
    def metadata(self):
        return dict(policy=self.label, checkpoints=self.plan["checkpoints"],
                    settings=self.plan["assistance"], initial_weight=self.weight,
                    blending=self.blending,
                    initially_enabled=self.enabled, data_role="shared_autonomy_pilot")

    # interpolate device samples to filtered operator twist in the base frame
    def motion(self, sample, mapper):
        previous, self.previous_sample = self.previous_sample, sample
        if sample is None or previous is None:
            self.operator_motion[:] = 0
        elif sample.received_at > previous.received_at:
            dt = max(0.002, sample.received_at - previous.received_at)
            linear = mapper.current_gain * mapper.translation_scale * (
                mapper.device_to_base @ ((sample.position - previous.position) / mapper.device_span)
            ) / dt
            turn = Rotation.from_quat(sample.quaternion_xyzw) * Rotation.from_quat(previous.quaternion_xyzw).inv()
            angular = mapper.orientation_to_base @ turn.as_rotvec() / dt
            # low pass operator motion for the opposition check
            self.operator_motion = 0.25 * np.r_[linear, angular] + 0.75 * self.operator_motion
        else:
            self.operator_motion *= 0.75
        return self.operator_motion.copy()

    # give blended cartesian command
    def blend(self, human, observation, dt, operator_motion=None):
        # bypass policy inference during direct control and holds
        if not self.enabled or not human.clutch_engaged:
            self.telemetry.update(enabled=self.enabled, weight=self.weight, alpha=0.0,
                                  blending=self.blending, target_weight=0.0, distance_m=None,
                                  reason="direct" if not self.enabled else "hold",
                                  policy_action=[0.0] * 6, uncertainty=None, inference_ms=0.0)
            self.alpha = 0.0
            return human
        start = time.monotonic()
        prediction = self.ensemble.predict(observation)
        elapsed = time.monotonic() - start
        policy = np.asarray(prediction["action"], dtype=float).reshape(6)
        if not np.isfinite(policy).all() or not np.isfinite(prediction["uncertainty"]):
            raise ValueError("Nonfinite policy prediction")
        vector = human.as_vector()
        intent = vector if operator_motion is None else operator_motion
        # yield for 0.3 seconds when operator motion opposes the policy
        for part, threshold in ((slice(0, 3), 0.01), (slice(3, 6), 0.10)):
            h, p = intent[part], policy[part]
            if (np.linalg.norm(h) > threshold and np.linalg.norm(p) > threshold / 5
                    and h @ p < -0.25 * np.linalg.norm(h) * np.linalg.norm(p)):
                self.override_until = time.monotonic() + 0.3
        opposed = time.monotonic() < self.override_until
        target, distance = self.weight, None
        if self.blending == "proximity":
            offset = observation.peg_to_hole_local
            # retain assistance during insertion
            distance = float(np.hypot(np.linalg.norm(offset[:2]), min(offset[2], 0.0)))
            p = self.proximity
            t = float(np.clip((p["far_distance_m"] - distance) /
                              (p["far_distance_m"] - p["near_distance_m"]), 0, 1))
            # smoothstep moves from the far weight to the near weight
            target = p["far_weight"] + (p["near_weight"] - p["far_weight"]) * t * t * (3 - 2 * t)
        # ramp assistance upward at one unit per second and yield immediately
        self.alpha = 0.0 if opposed else min(target, self.alpha + dt)
        action = (1 - self.alpha) * vector + self.alpha * policy
        # log effective authority and ensemble disagreement
        self.telemetry = dict(enabled=True, weight=self.weight, alpha=self.alpha,
            blending=self.blending, target_weight=target, distance_m=distance,
            reason="operator override" if opposed else "assisting", policy_action=policy.tolist(),
            operator_motion=np.asarray(intent).tolist(),
            uncertainty=float(prediction["uncertainty"]), inference_ms=elapsed * 1000,
            translation_disagreement=float(prediction["translation_disagreement"]),
            rotation_disagreement=float(prediction["rotation_disagreement"]))
        return CartesianCommand(action[:3], action[3:], timestamp=human.timestamp, source="shared")

    # advance the pen reference by the assisted policy motion
    def follow(self, mapper, dt, limits):
        if not self.alpha:
            return
        policy = np.asarray(self.telemetry["policy_action"])
        # bound the reference shift by the robot velocity limits
        for part, maximum in ((slice(0, 3), limits.max_linear_vel),
                              (slice(3, 6), limits.max_angular_vel)):
            policy[part] *= min(1.0, maximum / max(np.linalg.norm(policy[part]), 1e-12))
        mapper.target_position += self.alpha * policy[:3] * dt
        target = mapper.target_rotation.as_matrix()
        turn = Rotation.from_rotvec(self.alpha * policy[3:] * dt).as_matrix()
        # compose the base frame increment in the pen reference frame
        mapper.rotation_offset = mapper.rotation_offset @ target.T @ turn @ target
