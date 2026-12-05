"""Return simulated contact forces to the PHANToM with a force cap and stale-command watchdog."""

import ctypes
import threading
import time

import mujoco
import numpy as np

from .teleoperation import PHANTOM_TO_BASE


def contact_force(env, device_to_base=PHANTOM_TO_BASE):
    """
    Reaction on the peg; mj_contactForce points from geom1 to geom2.
    """
    force = np.zeros(3)
    local = np.zeros(6)
    for i in range(env.data.ncon):
        contact = env.data.contact[i]
        if env.peg_geom_id not in (contact.geom1, contact.geom2):
            continue
        mujoco.mj_contactForce(env.model, env.data, i, local)
        world = contact.frame.reshape(3, 3).T @ local[:3]
        force += world if contact.geom2 == env.peg_geom_id else -world
    return device_to_base.T @ force * 0.04


class HapticFeedback:
    max_force = 0.8
    timeout = 0.1

    def __init__(self, node, arm):
        from geometry_msgs.msg import WrenchStamped

        self.message_type = WrenchStamped
        # check the driver watchdog
        try:
            library = ctypes.CDLL("libsawSensablePhantom.so")
            library.phantom_cf_watchdog_version.restype = ctypes.c_char_p
            if library.phantom_cf_watchdog_version() != b"100ms-0.8N-v2":
                raise ValueError("Wrong driver version")
        except (OSError, AttributeError, ValueError) as error:
            raise RuntimeError(
                "Force feedback needs the driver watchdog patch; run scripts/prepare_haptics.sh"
            ) from error
        self.node = node
        self.lock = threading.Lock()
        self.target = np.zeros(3)
        self.command = np.zeros(3)
        self.strength = 1.0
        self.updated = 0.0
        self.last_tick = time.monotonic()
        self.publisher = node.create_publisher(WrenchStamped, f"/{arm}/servo_cf", 1)
        self.timer = node.create_timer(0.005, self.tick)

    def set_force(self, force=None):
        with self.lock:
            self.target = np.zeros(3) if force is None else np.asarray(force, dtype=float).copy()
            if not np.isfinite(self.target).all():
                self.target[:] = 0
            norm = np.linalg.norm(self.target)
            if norm > self.max_force:
                self.target *= self.max_force / norm
            self.target *= self.strength
            self.updated = time.monotonic() if force is not None else 0.0

    def tick(self):
        sample = self.node.snapshot()
        now = time.monotonic()
        with self.lock:
            valid = (
                sample is not None
                and 0 <= now - sample.received_at <= 0.1
                and now - self.updated <= self.timeout
            )
            if valid:
                delta = self.target - self.command
                norm = np.linalg.norm(delta)
                max_change = 4 * min(now - self.last_tick, 0.02)
                self.command = self.command + delta * min(1.0, max_change / max(norm, 1e-12))
            else:
                self.command = np.zeros(3)
            command = self.command.copy()
            self.last_tick = now
        msg = self.message_type()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z = map(float, command)
        self.publisher.publish(msg)

    def close(self):
        self.timer.cancel()
        self.set_force()
        self.tick()  # send zero before shutdown
