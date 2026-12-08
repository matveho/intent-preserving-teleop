"""Blend operator and ensemble commands."""

import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import CartesianCommand
from .learning import ACTEnsemble
from .task_state import rotation, task_metrics


# interpolate authority by distance to the opening
def proximity_weight(distance, settings):
    t = np.clip((settings["far_distance_m"] - distance) /
                (settings["far_distance_m"] - settings["near_distance_m"]), 0, 1)
    return float(settings["far_weight"] + (settings["near_weight"] - settings["far_weight"]) * t * t * (3 - 2 * t))


# compare translation and rotation separately with idle motion neutral
def agreement_score(human, policy):
    scores = []

    for part, threshold in ((slice(0, 3), 0.01), (slice(3, 6), 0.10)):
        h, p = human[part], policy[part]
        hn, pn = np.linalg.norm(h), np.linalg.norm(p)
        if hn > threshold and pn > threshold / 5:
            scores.append(float(np.clip((1 + h @ p / (hn * pn)) / 2, 0, 1)))
    return min(scores, default=1.0)


# each weight interpolates between ignoring and applying its factor
def full_weight(scores, weights, maximum):
    factors = {name: 1 - weights[name] * (1 - score) for name, score in scores.items()}
    return float(maximum * np.prod(list(factors.values()))), factors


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
        self.full = self.plan["assistance"]["full"]
        self.full_weights = self.full["weights"].copy()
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
        self.guided_gain = 5.0
        self.telemetry = dict(enabled=self.enabled, weight=self.weight, alpha=0.0,
                              blending=self.blending, target_weight=0.0, distance_m=None,
                              reason="ready", policy_action=[0.0] * 6,
                              uncertainty=None, inference_ms=0.0, full_weights=self.full_weights.copy())

    # pause assistance
    def suspend(self, reason):
        self.reset()
        self.telemetry.update(reason=self.fault or reason, fault=self.fault)

    # save episode metadata
    def metadata(self):
        return dict(policy=self.label, checkpoints=self.plan["checkpoints"],
                    settings=self.plan["assistance"], initial_weight=self.weight,
                    blending=self.blending, full_weights=self.full_weights.copy(),
                    initially_enabled=self.enabled, data_role="shared_autonomy_pilot")

    # interpolate device samples to filtered operator twist in the base frame
    def motion(self, sample, mapper):
        self.guided_gain = 1.0 if mapper.precision else 5.0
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

    # predict the policy command before assistance weighting
    def predict(self, observation):
        start = time.monotonic()
        prediction = self.ensemble.predict(observation)
        policy = np.asarray(prediction["action"], dtype=float).reshape(6).copy()
        if not np.isfinite(policy).all() or not np.isfinite(prediction["uncertainty"]):
            raise ValueError("Nonfinite policy prediction")
        if self.blending == "guided":
            frame = rotation(observation.hole_quat)
            axis = -frame[:, 2]
            policy[:3] -= axis * (axis @ policy[:3])
            metrics = task_metrics(observation)
            # trim residual policy error near the opening
            trim = 3.0 * np.clip((metrics["insertion_depth_m"] + 0.05) / 0.025, 0, 1)
            policy[:3] -= trim * (frame[:, :2] @ observation.peg_to_hole_local[:2])
            policy[3:] += trim * np.cross(rotation(observation.peg_quat)[:, 2], axis)
            prediction.update(metrics=metrics, trim=float(trim))
        prediction.update(action=policy, inference_ms=(time.monotonic() - start) * 1000)
        return prediction

    # give blended command
    def blend(self, human, observation, dt, operator_motion=None):
        # bypass policy inference during direct control and holds
        if not self.enabled or not human.clutch_engaged:
            self.telemetry.clear()
            self.telemetry.update(enabled=self.enabled, weight=self.weight, alpha=0.0,
                                  blending=self.blending, target_weight=0.0, distance_m=None,
                                  reason="direct" if not self.enabled else "hold",
                                  policy_action=[0.0] * 6, uncertainty=None, inference_ms=0.0,
                                  full_weights=self.full_weights.copy())
            self.alpha = 0.0
            return human

        prediction = self.predict(observation)
        policy = prediction["action"]
        vector = human.as_vector()
        intent = vector if operator_motion is None else operator_motion

        # cheat mode :)
        if self.blending == "guided":
            axis = -rotation(observation.hole_quat)[:, 2]
            metrics, trim = prediction["metrics"], prediction["trim"]
            near = metrics["insertion_depth_m"] > -0.025
            aligned = metrics["lateral_error_m"] < 0.001 and metrics["tilt_error_rad"] < 0.035
            blocked = near and not aligned

            # pen forward maps to (-y) independently of the target wall
            slow = metrics["insertion_depth_m"] > -(0.05 if self.guided_gain > 1 else 0.025)
            speed = self.guided_gain * float(np.clip(-intent[1], -0.04, 0.008 if slow else 0.04))
            if blocked and speed > 0:
                speed = 0.0
                self.operator_motion[1] = 0.0
            self.alpha = min(1.0, self.alpha + dt)
            action = self.alpha * policy
            action[:3] += axis * speed

            # logging
            self.telemetry = dict(enabled=True, weight=1.0, alpha=self.alpha, blending="guided",
                target_weight=1.0, reason="Depth control" if aligned else "Aligning",
                insertion_blocked=blocked, alignment_ready=aligned, alignment_correction_gain=float(trim),
                human_gain=self.guided_gain, human_action=np.r_[axis * speed, np.zeros(3)].tolist(),
                policy_action=policy.tolist(),
                uncertainty=float(prediction["uncertainty"]), inference_ms=prediction["inference_ms"],
                translation_disagreement=float(prediction["translation_disagreement"]),
                rotation_disagreement=float(prediction["rotation_disagreement"]))
            return CartesianCommand(action[:3], action[3:], timestamp=human.timestamp, source="shared")

        agreement = agreement_score(intent, policy)

        # yield for 0.3 seconds when operator motion opposes the policy
        if agreement < 0.375:
            self.override_until = time.monotonic() + 0.3
        opposed = time.monotonic() < self.override_until
        offset = observation.peg_to_hole_local

        # retain assistance during insertion
        distance = float(np.hypot(np.linalg.norm(offset[:2]), min(offset[2], 0.0)))
        proximity = proximity_weight(distance, self.proximity)
        scores = dict(confidence=1 / (1 + prediction["uncertainty"] / self.full["confidence_scale"]),
                      agreement=agreement, proximity=min(1.0, proximity / self.full["maximum_weight"]))
        target, factors = self.weight, {}
        if self.blending == "proximity":
            target = proximity
        elif self.blending == "full":
            target, factors = full_weight(scores, self.full_weights, self.full["maximum_weight"])

        # ramp assistance upward at one unit per second and yield immediately
        self.alpha = 0.0 if opposed else min(target, self.alpha + dt)
        action = (1 - self.alpha) * vector + self.alpha * policy

        # log effective authority and ensemble disagreement
        self.telemetry = dict(enabled=True, weight=self.weight, alpha=self.alpha,
            blending=self.blending, target_weight=target, distance_m=distance,
            scores=scores, factors=factors, full_weights=self.full_weights.copy(),
            reason="operator override" if opposed else "assisting", policy_action=policy.tolist(),
            operator_motion=np.asarray(intent).tolist(),
            uncertainty=float(prediction["uncertainty"]), inference_ms=prediction["inference_ms"],
            translation_disagreement=float(prediction["translation_disagreement"]),
            rotation_disagreement=float(prediction["rotation_disagreement"]))
        return CartesianCommand(action[:3], action[3:], timestamp=human.timestamp, source="shared")

    # advance the pen reference by the assisted policy motion
    def follow(self, mapper, dt, limits):
        if not self.alpha or self.blending == "guided":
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
