"""Write immutable trial logs, validate recordings and split wall demonstrations."""

from __future__ import annotations

# episode = [metadata, *steps, footer]

import hashlib
import json
import os
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .schema import BASE_FRAME, SCHEMA_VERSION

FORMAT_VERSION = "teleop-episode-v1"
FEATURE_FIELDS = (
    "ee_pos",
    "ee_quat",
    "ee_vel_linear",
    "ee_vel_angular",
    "joint_pos",
    "joint_vel",
    "joint_torque",
    "peg_pos",
    "peg_quat",
    "hole_pos",
    "hole_quat",
    "peg_to_hole_local",
    "wrench_ee",
    "in_contact",
    "peg_hole_contact",
    "total_contact_force_n",
)
FEATURE_SIZES = (3, 4, 3, 3, 7, 7, 7, 3, 4, 3, 4, 3, 6, 1, 1, 1)
UNITS = {
    "position": "m",
    "angle": "rad",
    "linear_velocity": "m/s",
    "angular_velocity": "rad/s",
    "force": "N",
    "torque": "N*m",
    "wall_time": "monotonic seconds",
    "simulation_time": "seconds since reset",
    "quaternion": "wxyz",
    "frame": BASE_FRAME,
    "action": "base-frame Cartesian twist",
}


# convert numpy values and paths for json encoding
def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


# value -> deterministic json with finite numbers
def canonical(value):
    return json.dumps(
        value, default=jsonable, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


# file bytes -> sha256 hex digest
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# observation -> numeric vector in feature field order
def features(observation):
    flat = observation.to_flat_dict() if hasattr(observation, "to_flat_dict") else observation
    values = [np.asarray(flat[k], dtype=np.float64).reshape(-1) for k in FEATURE_FIELDS]
    if tuple(v.size for v in values) != FEATURE_SIZES:
        raise ValueError("Observation dimensions do not match the schema")
    return np.concatenate(values)


class EpisodeWriter:
    """Write off the control loop and preserve interrupted recordings."""

    # background writer
    def __init__(self, directory, metadata):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.episode_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:12]
        )
        self.path = directory / (self.episode_id + ".jsonl")
        self.partial = self.path.with_suffix(".jsonl.partial")
        self.stream = self.partial.open("x", encoding="utf8")
        self.pending = queue.Queue(maxsize=2000)
        self.write_error = None
        self.worker = threading.Thread(target=self._drain, daemon=True, name="episode-writer")
        self.worker.start()
        self.steps = 0
        self.closed = False
        self.metadata = dict(
            metadata,
            episode_id=self.episode_id,
            format=FORMAT_VERSION,
            schema_version=SCHEMA_VERSION,
            units=UNITS,
            feature_fields=FEATURE_FIELDS,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._write({"kind": "metadata", "metadata": self.metadata})

    # record to queued json line
    def _write(self, record):
        if self.write_error:
            raise OSError("Episode write failed; partial recording retained") from self.write_error
        try:
            self.pending.put_nowait(canonical(record) + "\n")
        except queue.Full as error:
            raise OSError("Recording storage stalled; partial recording retained") from error

    # write until the none is recieved
    def _drain(self):
        while True:
            line = self.pending.get()
            if line is None:
                return
            try:
                if self.write_error is None:
                    self.stream.write(line)
                    self.stream.flush()
            except OSError as error:
                self.write_error = error

    # observation/actions -> one recorded control step
    def append(
        self,
        observation,
        result,
        human,
        command,
        *,
        monotonic_time,
        phantom=None,
        assistance=0.0,
    ):
        if self.closed:
            raise RuntimeError("Episode already closed")
        self._write(
            {
                "kind": "step",
                "index": self.steps,
                "monotonic_time": float(monotonic_time),
                "observation": observation.to_flat_dict(),
                "next_observation": result.observation.to_flat_dict(),
                "human_action": human.as_vector(),
                "command_action": command.as_vector(),
                "executed_action": result.executed_twist,
                "command_mode": command.mode,
                "command_source": command.source,
                "command_timestamp": command.timestamp,
                "clutch_engaged": command.clutch_engaged,
                "phantom": phantom,
                "assistance": assistance,
                "status": result.status.value,
                "info": result.info,
            }
        )
        self.steps += 1

    # write the outcome and finalize
    def finish(self, outcome, reason=""):
        if self.closed:
            return self.path
        self._write({"kind": "end", "outcome": outcome, "reason": reason, "steps": self.steps})
        self.pending.put(None)
        self.worker.join()
        if self.write_error:
            self.stream.close()
            raise OSError("Episode write failed; partial recording retained") from self.write_error
        os.fsync(self.stream.fileno())
        self.stream.close()
        # preserve existing recordings
        os.link(self.partial, self.path)
        self.partial.unlink()
        self.closed = True
        return self.path


# jsonl to (metadata, steps, footer)
def read_episode(path):
    with Path(path).open(encoding="utf8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records or records[0].get("kind") != "metadata":
        raise ValueError("Missing metadata")
    if records[-1].get("kind") != "end":
        raise ValueError("Incomplete episode (missing footer)")
    if any(row.get("kind") != "step" for row in records[1:-1]):
        raise ValueError("Unexpected record")
    return records[0]["metadata"], records[1:-1], records[-1]


# mark episode excluded
def exclude_episode(path, reason="discarded the attempt"):
    path = Path(path)
    meta, _, _ = read_episode(path)
    annotation = path.parent / "excluded" / (meta["episode_id"] + ".json")
    annotation.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        episode_id=meta["episode_id"],
        raw_sha256=sha256(path),
        excluded=True,
        reason=reason,
        excluded_utc=datetime.now(timezone.utc).isoformat(),
    )
    temporary = annotation.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(annotation)
    return record


# episode to dict(valid, successful, excluded, errors)
def validate_episode(path):
    report = dict(path=str(path), valid=False, successful=False, excluded=False, errors=[])
    try:
        meta, rows, end = read_episode(path)
        report.update({k: meta[k] for k in ("episode_id", "operator", "seed", "phase", "control_mode")})
        report.update(outcome=end["outcome"], steps=len(rows))
        report["excluded"] = (Path(path).parent / "excluded" / (meta["episode_id"] + ".json")).exists()
        if not rows or end["steps"] != len(rows):
            raise ValueError("Empty episode or footer length mismatch")
        dt = 1 / meta["config"]["control_limits"]["control_hz"]
        previous = None
        for i, row in enumerate(rows):
            o, n = row["observation"], row["next_observation"]
            if row["index"] != i or n["step_index"] != o["step_index"] + 1:
                raise ValueError(f"Missing/reordered sample {i}")
            if abs(n["timestamp"] - o["timestamp"] - dt) > 1e-6:
                raise ValueError(f"Simulation timing at {i}")
            actions = [row[k] for k in ("human_action", "command_action", "executed_action")]
            if np.asarray(actions).shape != (3, 6):
                raise ValueError(f"Action dimensions at {i}")
            values = np.concatenate([features(o), features(n), np.ravel(actions),
                                     [row["monotonic_time"], o["timestamp"], n["timestamp"]]])
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid values at {i}")
            if previous is not None:
                if o != previous["next_observation"]:
                    raise ValueError(f"Observation discontinuity at {i}")
                if row["monotonic_time"] <= previous["monotonic_time"]:
                    raise ValueError(f"Non-increasing timestamp at {i}")
            previous = row
        if end["outcome"] == "success" and rows[-1]["status"] != "success":
            raise ValueError("Success not confirmed by backend")
        report["valid"] = True
        report["successful"] = end["outcome"] == "success" and not report["excluded"]
    except (KeyError, ValueError, TypeError, OSError, ZeroDivisionError) as error:
        report["errors"] = [str(error)]
    return report


# demonstrations 80/20 split; grp by seed and pose
def make_split(directory, output):
    from .curriculum import RESERVED_SEEDS

    output = Path(output).resolve()
    eligible = []
    for path in sorted(Path(directory).resolve().glob("*.jsonl")):
        report = validate_episode(path)
        if not (report["successful"] and report["phase"] == "demonstration"
                and report["control_mode"] == "direct"):
            continue
        meta, _, _ = read_episode(path)
        params = meta["episode_params"]
        if (params.get("insertion_layout") != "horizontal" or meta.get("synthetic")
                or meta["seed"] in RESERVED_SEEDS):
            continue
        pose = {k: params.get(k) for k in ("hole_pos", "hole_yaw_rad", "start_target_pos")}
        eligible.append(dict(episode_id=meta["episode_id"], path=os.path.relpath(path, output.parent),
            sha256=sha256(path), seed=meta["seed"],
            pose_hash=hashlib.sha256(canonical(pose).encode()).hexdigest()))
    # group repeated configurations in the same split
    groups = []
    for episode in eligible:
        related = [g for g in groups if any(e["seed"] == episode["seed"]
                    or e["pose_hash"] == episode["pose_hash"] for e in g)]
        group = [episode]
        for previous in related:
            groups.remove(previous)
            group.extend(previous)
        groups.append(group)
    if len(groups) < 2:
        raise ValueError("Need successful demonstrations from at least two configurations")
    np.random.default_rng(42).shuffle(groups)
    train, validation = [], []
    target = max(1, round(len(eligible) * 0.2))
    for i, group in enumerate(groups):
        (validation if len(validation) < target and i < len(groups) - 1 else train).extend(group)
    manifest = dict(version="episode-split-v2", feature_fields=FEATURE_FIELDS,
                    seed=42, train=train, validation=validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    return manifest
