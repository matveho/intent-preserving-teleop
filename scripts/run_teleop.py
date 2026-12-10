#!/usr/bin/env python3

"""Run wall teleoperation and shared control at 50 Hz; record trials and render in a separate process."""

import argparse
import multiprocessing
import os
import queue
import sys
import threading
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.setswitchinterval(0.001)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Joy

from intent_preserving_teleop.collection import CollectionSession
from intent_preserving_teleop.curriculum import apply_profile
from intent_preserving_teleop.haptics import HapticFeedback, contact_force
from intent_preserving_teleop.operator_ui import BLENDING_MODES, DisplayProcess
from intent_preserving_teleop.schema import CartesianCommand, EpisodeConfig
from intent_preserving_teleop.simulation import KinovaPegInHoleEnv
from intent_preserving_teleop.shared_control import SharedControl
from intent_preserving_teleop.teleoperation import DeviceButtons, PoseSample, PoseTeleop


class PhantomInput(Node):
    # subscribe to the latest pose and pen buttons
    def __init__(self, arm, events):
        super().__init__("phantom_mujoco_teleop")
        self.lock = threading.Lock()
        self.sample = None
        self.stamp = -1
        self.events = events
        self.buttons = DeviceButtons()
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(PoseStamped, f"/{arm}/measured_cp", self.pose, qos)
        for name in ("front", "back"):
            self.create_subscription(
                Joy, f"/{arm}/{name}", lambda msg, n=name: self.button(n, msg), 10
            )

    # button changes to control events
    def button(self, name, msg):
        if not msg.buttons:
            return
        with self.lock:
            actions = self.buttons.update(name, bool(msg.buttons[0]), time.monotonic())
        for action in actions:
            self.events.put(action)

    # cache valid poses with receive timestamps
    def pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        with self.lock:
            # ignore old samples without refreshing the watchdog
            if stamp <= self.stamp:
                return
            sample = PoseSample(
                np.array([p.x, p.y, p.z]),
                np.array([q.x, q.y, q.z, q.w]),
                time.monotonic(),
                stamp,
                self.buttons.states.copy(),
            )
            if (
                not np.isfinite(np.r_[sample.position, sample.quaternion_xyzw]).all()
                or np.linalg.norm(sample.quaternion_xyzw) < 1e-6
            ):
                self.sample = None
            else:
                self.sample = sample
            self.stamp = stamp

    # read the pose under the callback lock
    def snapshot(self):
        with self.lock:
            return self.sample


# run collection and shared control at 50 hz
def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Initial setup; otherwise resume collection progress")
    parser.add_argument("--operator", default=os.environ.get("USER", "operator"))
    parser.add_argument("--episodes-dir", type=Path, default=root / "data/episodes")
    parser.add_argument("--force-feedback", action="store_true", help="Enable the patched driver feedback")
    parser.add_argument("--evaluation-protocol", type=Path, help="Run conditions from an evaluation protocol")
    args = parser.parse_args()
    evaluation_protocol = None
    evaluation_index = 0
    evaluation_saved, evaluation_remaining, evaluation_ratings = {}, [], []
    if args.evaluation_protocol:
        import json
        from intent_preserving_teleop.evaluation import read_rating, saved_trials
        evaluation_protocol = json.loads(args.evaluation_protocol.read_text(encoding="utf8"))
        if not evaluation_protocol.get("trial_order"):
            parser.error("Evaluation protocol has no trial conditions")
        evaluation_saved = saved_trials(args.evaluation_protocol.parent)
        evaluation_remaining = [i for i in range(1, len(evaluation_protocol["trial_order"]) + 1)
                                if i not in evaluation_saved]
        evaluation_ratings = [meta["episode_id"] for meta in evaluation_saved.values()
                              if not read_rating(args.evaluation_protocol.parent, meta["episode_id"])]
    policy = shared = SharedControl(root)
    workspace = "test"
    testing = not evaluation_protocol
    testing_active, testing_status = False, None
    show_vectors = not evaluation_protocol
    policy_vector, last_preview = np.zeros(3), 0.0
    # keep demonstrations separate from assisted trials
    sessions = {
        "test": CollectionSession(args.episodes_dir if evaluation_protocol else root / "data/shared_autonomy/pilot/episodes", args.operator, "evaluation" if evaluation_protocol else "practice", root),
        "train": CollectionSession(args.episodes_dir, args.operator, "demonstration", root),
    }
    setups = {}
    for name, profile in (("test", "robust"), ("train", "varied")):
        config = apply_profile(EpisodeConfig(), profile)
        config.success_criteria.max_episode_steps = round(30 * config.control_limits.control_hz)
        if name == "test" and testing:
            config.success_criteria.max_episode_steps = 0
        seed = sessions[name].last_seed(default=40000 if name == "test" else 0)
        if name == "test" and args.seed is not None:
            seed = args.seed
        setups[name] = config, seed
    session = sessions[workspace]
    config, seed = setups[workspace]
    config.seed = seed
    env = KinovaPegInHoleEnv(config=config, nullspace_gain=0.0)
    obs = env.reset(seed=seed)
    # warm inference before starting control
    for _ in range(3):
        policy.ensemble.predict(obs)
    policy.reset()
    mapper = PoseTeleop(config.control_limits)
    events = multiprocessing.get_context("spawn").Queue()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PhantomInput("arm", events)
    feedback = HapticFeedback(node, "arm") if args.force_feedback else None
    feedback_enabled, feedback_force = bool(feedback), 0.8
    if evaluation_saved:
        settings = evaluation_saved[max(evaluation_saved)]["teleop_settings"]
        mapper.precision, mapper.auto_precision = settings["precision"], settings["auto_precision"]
        mapper.current_gain = 0.2 if mapper.precision else 1.0
        feedback_force = settings.get("feedback_limit_n", 0.8)
        if feedback:
            feedback.strength = feedback_force / 0.8
    reposition = failure_preview = False
    success_started = None
    last_key_events = {}

    # record the active control settings
    def configure_session():
        session.teleop_settings = dict(
            auto_precision=mapper.auto_precision, precision=mapper.precision,
            mapping="wall-v1", force_feedback=feedback_enabled, feedback_limit_n=feedback_force,
            motion_vectors=show_vectors,
            **({"shared_autonomy": shared.metadata()} if shared else {}),
        )
        if evaluation_protocol and workspace == "test" and evaluation_index:
            trial = evaluation_protocol["trial_order"][evaluation_index - 1]
            session.teleop_settings["evaluation"] = {
                "condition": trial["condition"], "trial": evaluation_index,
                "pair": trial["pair"],
                "protocol": args.evaluation_protocol.name,
            }

    # check the pose age
    def fresh(sample):
        return sample is not None and 0 <= time.monotonic() - sample.received_at <= mapper.timeout

    # hold position and clear feedback
    def hold(clear_cue=True):
        nonlocal success_started
        if clear_cue:
            success_started = None
        env.hold()
        if feedback and success_started is None:
            feedback.set_force()

    # reset the scene and pen reference
    def reset_trial(rotation=False):
        nonlocal obs, mapper, reposition, failure_preview, next_tick, last_preview
        policy_vector[:] = 0
        last_preview = 0.0
        policy.reset(config.domain_randomization.wall_position)
        obs = env.reset(seed=seed, config=config)
        precision, automatic = mapper.precision, mapper.auto_precision
        mapper = PoseTeleop(config.control_limits)
        mapper.precision, mapper.auto_precision = precision, automatic
        mapper.current_gain = 0.2 if precision else 1.0
        if fresh(sample):
            mapper.reanchor(sample, obs, rotation=rotation)
        hold()
        reposition = failure_preview = False
        configure_session()
        display.reset(env, "diagonal")
        next_tick = time.monotonic()

    # receive ros messages on a separate thread
    def spin():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    configure_session()
    worker = threading.Thread(target=spin, daemon=True)
    worker.start()
    display = None
    next_tick = time.monotonic()
    try:
        display = DisplayProcess(events, "diagonal", bool(feedback))
        display.reset(env, "diagonal")
        while rclpy.ok() and display.is_running():
            desktop_locked, display_stalled = display.locked, display.stalled
            if desktop_locked:
                testing_active = False
                failure_preview = False
                hold()
                session.finish("aborted", "Desktop locked during recording")
                session.outcome, session.message = "blocked", "Unlock the desktop, then press Start."
            sample = node.snapshot()
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    break
                if event == "quit":
                    raise KeyboardInterrupt
                if isinstance(event, tuple):
                    if len(event) == 4 and event[0] == "evaluation_rating":
                        from intent_preserving_teleop.evaluation import rate_trial
                        _, episode_id, rating, comment = event
                        if rating is not None:
                            rate_trial(args.evaluation_protocol.parent, episode_id, rating, comment)
                        if episode_id in evaluation_ratings:
                            evaluation_ratings.remove(episode_id)
                        continue
                    name, value = event
                    if name == "workspace":
                        if value == workspace:
                            continue
                        if session.writer:
                            session.message = "Stop this trial before switching tabs."
                            continue
                        setups[workspace] = config, seed
                        policy.suspend("mode changed")
                        workspace, session = value, sessions[value]
                        testing = workspace == "test" and not evaluation_protocol
                        testing_active, testing_status = False, None
                        shared = policy if workspace == "test" else None
                        config, seed = setups[workspace]
                        reset_trial(rotation=True)
                        session.outcome, session.outcome_detail, session.message = "ready", "", ""
                    elif name == "assistance" and shared and not evaluation_protocol:
                        shared.enabled = bool(value)
                        shared.fault = ""
                        shared.reset()
                        hold()
                        if fresh(sample):
                            mapper.reanchor(sample, obs, rotation=True)
                        configure_session()
                    elif name == "blending" and shared and not evaluation_protocol:
                        shared.blending = value
                        shared.reset()
                        hold()
                        if fresh(sample):
                            mapper.reanchor(sample, obs, rotation=True)
                        configure_session()
                    elif name == "assistance_weight" and shared:
                        shared.weight = float(np.clip(value, 0, shared.plan["assistance"]["maximum_weight"]))
                    elif name in ("full_confidence", "full_agreement", "full_proximity") and shared:
                        shared.full_weights[name.removeprefix("full_")] = float(np.clip(value, 0, 1))
                    elif name == "show_vectors" and not evaluation_protocol:
                        show_vectors = bool(value)
                    elif name == "feedback_force":
                        feedback_force = float(np.clip(value, 0, 0.8))
                        if feedback:
                            feedback.strength = feedback_force / 0.8
                            feedback.set_force()
                        configure_session()
                    elif name in ("phase", "profile", "wall_position") and not shared and not session.writer:
                        if name == "phase":
                            session.phase = value
                        elif name == "profile":
                            config = apply_profile(config, value)
                        else:
                            config.domain_randomization.wall_position = value
                    elif name == "reposition" and reposition != value:
                        event = 32
                        last_key_events.pop(32, None)
                    if isinstance(event, tuple):
                        continue
                if event == "hardware_stop":
                    testing_active = False
                    failure_preview = False
                    policy.suspend("stopped")
                    session.discard()
                    if testing:
                        session.outcome = "stopped"
                    feedback_enabled, reposition = False, True
                    hold()
                    configure_session()
                    continue
                if (desktop_locked or display_stalled) and event in (78, 82):
                    continue
                if session.writer and event in (65, 72):
                    session.message = "Stop the trial before changing control settings."
                    continue
                # debounce keyboard and pen shortcuts
                if event in (32, 48, 49, 50, 51, 52, 65, 66, 72, 78, 80, 82, 83, 88):
                    event_time = time.monotonic()
                    if event_time - last_key_events.get(event, 0) < 0.7:
                        continue
                    last_key_events[event] = event_time
                if event in range(290, 296):
                    display.select_camera(("overview", "alignment", "diagonal", "front", "wrist", "side")[event - 290])
                elif event in range(49, 53) and shared and not evaluation_protocol:
                    events.put(("blending", tuple(BLENDING_MODES.values())[event - 49]))
                elif event in (48, 66) and shared and not evaluation_protocol:
                    events.put(("assistance", not shared.enabled))
                elif event == 72 and feedback:
                    feedback_enabled = not feedback_enabled
                    feedback.set_force()
                    configure_session()
                elif event == 32:
                    policy.suspend("hold")
                    if reposition:
                        if not fresh(sample):
                            continue
                        mapper.reanchor(sample, obs, rotation=True)
                    reposition = not reposition
                    hold()
                elif event == 65:
                    mapper.auto_precision = not mapper.auto_precision
                    configure_session()
                elif event == 83:
                    testing_active = False
                    failure_preview = False
                    policy.suspend("stopped")
                    session.finish("aborted", "Operator stopped and retained this attempt")
                    if testing:
                        session.outcome, session.outcome_detail, session.message = "stopped", "", ""
                    hold()
                elif event == 80 and fresh(sample):
                    mapper.reanchor(sample, obs, not mapper.precision)
                elif event in (78, 82):
                    if testing and event == 82:
                        if session.outcome in ("success", "failure"):
                            session.outcome = "running" if testing_active else "ready"
                            session.outcome_detail, session.message = "", ""
                        success_started = None
                        continue
                    if evaluation_protocol and evaluation_ratings:
                        continue
                    if evaluation_protocol and not evaluation_index:
                        event = 78
                    failure_preview = False
                    testing_active = False
                    policy.reset()
                    policy.fault = ""
                    hold()
                    if event == 82 and not session.writer:
                        session.discard()
                    session.finish("aborted", "Operator reset unfinished attempt", discard=event == 82)
                    if not fresh(sample):
                        session.outcome, session.message = "blocked", "Waiting for a valid PHANToM pose."
                        continue
                    if event == 78 and not evaluation_protocol:
                        seed = session.next_seed(seed)
                    if evaluation_protocol and workspace == "test" and event == 78:
                        if not evaluation_remaining:
                            session.message = "Evaluation complete. Close the app or use Report mode."
                            continue
                        evaluation_index = evaluation_remaining.pop(0)
                        trial = evaluation_protocol["trial_order"][evaluation_index - 1]
                        condition, seed = trial["condition"], trial["seed"]
                        config.seed = seed
                        shared.enabled = condition == "aggressive"
                        shared.blending = "proximity"
                        shared.fault = ""
                    reset_trial()
                    configure_session()
                    if testing:
                        testing_active, testing_status = True, None
                        session.outcome, session.outcome_detail, session.message = "running", "", ""
                    else:
                        session.start(env)
                elif event == 88 and not testing:
                    failure_preview = False
                    policy.suspend("discarded")
                    session.discard()
                    hold()
            sample = node.snapshot()
            now = time.monotonic()
            if session.writer and session.remaining_s <= 0:
                hold()
                session.finish("failure_timeout", "30-second wall-clock limit reached")
                failure_preview = True
            human_intent = shared.motion(sample, mapper) if shared else None
            human = mapper.command(sample, obs, now)
            if human is not None and reposition:
                human = CartesianCommand.zero(timestamp=now, source="human")
                human.clutch_engaged = False
            command = human
            predicted = False
            active = (not desktop_locked and not display_stalled and command is not None
                      and (testing_active or session.writer is not None or failure_preview))
            if shared:
                if active and not reposition and not failure_preview and not shared.fault:
                    try:
                        command = shared.blend(human, obs, config.control_limits.control_dt, human_intent)
                        predicted = shared.enabled and human.clutch_engaged
                        # recheck the device after inference
                        if not fresh(node.snapshot()) or time.monotonic() - human.timestamp > mapper.timeout:
                            raise RuntimeError("PHANToM pose expired during inference")
                    except (RuntimeError, ValueError, KeyError) as error:
                        shared.fault = str(error)
                        shared.suspend("policy stopped")
                        session.finish("failure_policy", str(error))
                        session.message = "Policy stopped: " + str(error) + ". Press Start to retry."
                else:
                    shared.suspend("hold" if reposition else "waiting")
                active = active and not shared.fault
            vectors = None
            if show_vectors and not desktop_locked and not display_stalled:
                if policy.fault:
                    policy_vector[:] = 0
                elif predicted and active:
                    policy_vector[:] = shared.telemetry["policy_action"][:3]
                    last_preview = now
                elif not policy.fault and now - last_preview >= 0.05:
                    # preview only when inference was not already used for control
                    try:
                        policy_vector[:] = policy.predict(obs)["action"][:3]
                    except (RuntimeError, ValueError, KeyError):
                        policy_vector[:] = 0
                    last_preview = now
                vectors = np.array([
                    human.linear if human is not None and human.clutch_engaged else np.zeros(3),
                    policy_vector,
                    command.linear if active and not reposition else np.zeros(3),
                ])
                if predicted and active and shared.blending == "guided":
                    vectors[0] = shared.telemetry["human_action"][:3]
            if active:
                recording, before = bool(session.writer), obs
                result = env.step(command)
                obs = result.observation
                result.info["teleop"] = dict(
                    auto_precision=mapper.auto_precision, precision=mapper.precision,
                    gain=mapper.current_gain, force_feedback=feedback_enabled,
                    feedback_limit_n=feedback_force,
                    motion_vectors=show_vectors,
                )
                if shared:
                    result.info["shared_autonomy"] = shared.telemetry.copy()
                    if not result.done or testing:
                        shared.follow(mapper, config.control_limits.control_dt, config.control_limits)
                if testing:
                    status = result.status.value
                    if result.done and status != testing_status and session.outcome == "running":
                        session.outcome = "success" if status == "success" else "failure"
                        session.outcome_detail = status.removeprefix("failure_").replace("_", " ")
                        if status == "success" and feedback_enabled:
                            success_started = time.monotonic()
                    testing_status = status
                if recording:
                    if result.done:
                        hold()
                    session.append(before, result, human, command, sample, now,
                        feedback_force=feedback.command.copy() if feedback else None)
                    if result.status.value == "success" and feedback_enabled:
                        success_started = time.monotonic()
                    if result.done and result.status.value.startswith("failure"):
                        # allow unrecorded manual motion after failure
                        failure_preview = True
                        mapper.reanchor(sample, obs)
                if shared and result.done and not testing:
                    shared.suspend("trial ended")
                if feedback:
                    force = contact_force(env, mapper.device_to_base)
                    if shared and shared.enabled and shared.blending == "guided" and shared.telemetry.get("insertion_blocked"):
                        force[2] += 0.4
                    feedback.set_force(force
                        if feedback_enabled and not reposition and not (recording and result.done) else None)
            else:
                hold(clear_cue=False)
                if session.writer and display_stalled:
                    session.finish("failure_display_loss", "Display stopped responding")
                    failure_preview = False
                if session.writer and command is None:
                    session.finish("failure_comm_loss", "missing, stale, or invalid device pose")
                    failure_preview = True
                env.data.qvel[:] = 0
            # two short vertical taps after a successful trial
            if feedback and success_started is not None:
                elapsed = time.monotonic() - success_started
                if elapsed >= 0.8 or not feedback_enabled or reposition or desktop_locked or display_stalled or not fresh(sample):
                    success_started = None
                    feedback.set_force()
                else:
                    phase = elapsed % 0.4
                    pulse = 0.45 * np.sin(np.pi * phase / 0.3) if phase < 0.3 else 0.0
                    feedback.set_force(np.array([0.0, pulse, 0.0]))
            display.publish(
                env, obs, session, precision=mapper.precision, seed=seed,
                reposition=reposition, feedback=feedback_enabled, auto_precision=mapper.auto_precision,
                profile=config.domain_randomization.profile,
                wall_position=config.domain_randomization.wall_position,
                shared=shared.telemetry if shared else None, workspace=workspace,
                vectors=vectors, show_vectors=show_vectors,
                evaluation=bool(evaluation_protocol),
                evaluation_prompt=(evaluation_ratings[0] if evaluation_ratings else
                                   session.last_path.stem if evaluation_protocol and session.last_path else None),
                evaluation_complete=bool(evaluation_protocol and not evaluation_remaining and not session.writer),
            )
            # maintain the control rate without catch up bursts
            next_tick = max(next_tick + config.control_limits.control_dt, time.monotonic())
            time.sleep(max(0, next_tick - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if feedback:
            feedback.close()
        session.finish("aborted", "window closed or interrupted")
        if display:
            display.close()
        rclpy.shutdown()
        worker.join(timeout=2)
        events.cancel_join_thread()
        events.close()
        node.destroy_node()
        env.close()


if __name__ == "__main__":
    main()
