"""Record wall trials, validate saved episodes"""

import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from .curriculum import RESERVED_SEEDS
from .data import EpisodeWriter, exclude_episode, validate_episode


class CollectionSession:
    def __init__(self, directory, operator, phase, root):
        self.directory = Path(directory)
        self.operator, self.phase = operator, phase
        self.writer = self.started_at = self.last_path = self.last_report = None
        self.message = self.outcome_detail = ""
        self.outcome = "ready"
        self.trial_limit_s = 30.0
        self.teleop_settings, self.reports = {}, {}
        self.revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
            text=True, capture_output=True).stdout.strip()
        self.refresh_progress()

    def refresh_progress(self):
        self.history = []
        successes = 0
        for path in sorted(self.directory.glob("*.jsonl*")):
            try:
                with path.open() as stream:
                    meta = json.loads(next(stream))["metadata"]
                self.history.append(meta)
                if (path.suffix != ".jsonl" or meta.get("phase") != "demonstration"
                        or meta.get("control_mode") != "direct" or meta.get("synthetic")
                        or meta["episode_params"].get("insertion_layout") != "horizontal"):
                    continue
                if path.name not in self.reports:
                    self.reports[path.name] = validate_episode(path)
                successes += int(self.reports[path.name]["successful"])
            except (OSError, ValueError, KeyError, StopIteration):
                continue
        self.history.sort(key=lambda m: m.get("created_utc", ""))
        self.progress = dict(successes=successes)

    def last_seed(self, default=0):
        seeds = [m["seed"] for m in self.history if isinstance(m.get("seed"), int)]
        return seeds[-1] if seeds else default

    def next_seed(self, current):
        used = {m.get("seed") for m in self.history} | RESERVED_SEEDS
        candidate = current + 1
        while candidate in used:
            candidate += 1
        return candidate

    @property
    def remaining_s(self):
        return max(0.0, self.trial_limit_s - (time.monotonic() - self.started_at)) if self.writer else self.trial_limit_s

    def start(self, env):
        if self.writer:
            return False
        shared_settings = self.teleop_settings.get("shared_autonomy", {})
        assisted = bool(shared_settings.get("initially_enabled", "shared_autonomy" in self.teleop_settings))
        if self.phase == "demonstration" and assisted:
            self.outcome, self.message = "blocked", "Demonstrations require direct control."
            return False
        self.writer = EpisodeWriter(self.directory, dict(
            operator=self.operator, phase=self.phase,
            control_mode="assisted" if assisted else "direct",
            assistance="policy" if assisted else "none",
            seed=env.config.seed, config=asdict(env.config), episode_params=env.episode_params,
            realtime=True, revision=self.revision, trial_limit_s=self.trial_limit_s,
            teleop_settings=self.teleop_settings.copy(),
            **({"evaluation": self.teleop_settings["evaluation"]}
               if "evaluation" in self.teleop_settings else {})))
        self.started_at = time.monotonic()
        self.outcome, self.outcome_detail, self.message = "recording", "", ""
        return True

    def finish(self, outcome, reason="", discard=False):
        if not self.writer:
            return
        path = self.writer.finish(outcome, reason)
        self.writer = self.started_at = None
        self.last_path = path
        if discard:
            exclude_episode(path, reason)
        self._report(path)

    def _report(self, path):
        report = self.last_report = validate_episode(path)
        self.reports[path.name] = report
        directory = self.directory.parent / "validation"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / (path.stem + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        self.refresh_progress()
        outcome = report.get("outcome", "incomplete")
        self.outcome = ("discarded" if report["excluded"] else "invalid" if not report["valid"]
                        else "success" if report["successful"] else "stopped" if outcome == "aborted" else "failure")
        self.outcome_detail = outcome.removeprefix("failure_").replace("_", " ")
        self.message = "; ".join(report["errors"][:2]) if not report["valid"] else ""
        print(f"{path.name}: {self.outcome}", flush=True)

    def discard(self):
        if self.writer:
            self.finish("aborted", "Operator discarded", discard=True)
        elif self.last_path and not self.last_report["excluded"]:
            exclude_episode(self.last_path, "Operator discarded")
            self._report(self.last_path)

    def append(self, obs, result, human, command, sample, now, feedback_force=None):
        if not self.writer:
            return
        self.writer.append(obs, result, human, command, monotonic_time=now,
            phantom=dict(position=sample.position, quaternion_xyzw=sample.quaternion_xyzw,
                received_at=sample.received_at, ros_stamp_ns=sample.ros_stamp_ns,
                buttons=sample.buttons, valid=True, feedback_force_device_n=feedback_force),
            assistance=result.info.get("shared_autonomy", {}).get("alpha", 0.0))
        if result.done:
            self.finish(result.status.value)
