"""Small randomized direct-versus-assisted teleoperation evaluation."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intent_preserving_teleop.data import read_episode, validate_episode

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("direct", "aggressive")


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf8") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


# finished attempts indexed by their original trial number
def saved_trials(directory):
    saved = {}
    for path in sorted((Path(directory) / "episodes").glob("*.jsonl")):
        try:
            metadata, _, _ = read_episode(path)
        except (OSError, ValueError, KeyError):
            continue
        trial = metadata.get("evaluation", {}).get("trial")
        if trial and not (path.parent / "excluded" / f"{path.stem}.json").exists():
            saved[trial] = metadata
    return saved


# an interrupted rating is treated as missing
def read_rating(directory, episode_id):
    try:
        return json.loads((Path(directory) / "ratings" / f"{episode_id}.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}


def create_protocol(directory: Path, operator: str, trials: int, seed: int | None = None):
    if trials < 2 or trials % 2:
        raise ValueError("Trial count must be an even number of at least 2.")
    rng = random.Random(seed)
    pairs = []
    for pair in range(trials // 2):
        pair_seed = 60000 + pair
        pair_order = [
            {"condition": condition, "seed": pair_seed, "pair": pair + 1}
            for condition in CONDITIONS
        ]
        rng.shuffle(pair_order)
        pairs.append(pair_order)
    rng.shuffle(pairs)
    order = [trial for pair in pairs for trial in pair]
    protocol = {
        "format": "teleop-evaluation-v1",
        "operator": operator,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "random_seed": seed,
        "practice": trials <= 2,
        "trial_order": order,
        "instructions": "Use the same task instructions for every attempt. Rate ease of use from 1 (very difficult) to 5 (very easy) after each attempt.",
    }
    _json(directory / "protocol.json", protocol)
    return protocol


def rate_trial(directory: Path, episode_id: str, rating: int, comment: str = ""):
    if not 1 <= int(rating) <= 5:
        raise ValueError("Ease rating must be between 1 and 5.")
    _json(directory / "ratings" / f"{episode_id}.json", {
        "episode_id": episode_id, "ease_rating": int(rating), "comment": comment.strip()
    })


def make_report(directory: Path, output_directory: Path | None = None):
    directory = Path(directory)
    output_directory = Path(output_directory) if output_directory else ROOT / "report" / "evaluation" / directory.name
    groups = defaultdict(list)
    excluded = []
    for path in sorted((directory / "episodes").glob("*.jsonl")):
        try:
            metadata, rows, footer = read_episode(path)
        except (OSError, ValueError, KeyError):
            continue
        evaluation = metadata.get("evaluation", {})
        condition = evaluation.get("condition")
        if condition not in CONDITIONS:
            continue
        validation = validate_episode(path)
        if validation["excluded"]:
            annotation = json.loads((path.parent / "excluded" / f"{path.stem}.json").read_text(encoding="utf8"))
            excluded.append({"episode_id": metadata["episode_id"], "trial": evaluation.get("trial"),
                             "condition": condition, "outcome": footer["outcome"], "reason": annotation["reason"]})
            continue
        rating = read_rating(directory, metadata["episode_id"])
        elapsed = (max(0.0, rows[-1]["monotonic_time"] - rows[0]["monotonic_time"])
                   if rows else None)
        final = rows[-1]["next_observation"] if rows else None
        position_error = (sum(float(v) ** 2 for v in final["peg_to_hole_local"]) ** 0.5
                          if final else None)
        lateral_error = (sum(float(v) ** 2 for v in final["peg_to_hole_local"][:2]) ** 0.5
                         if final else None)
        groups[condition].append({
            "condition": condition,
            "episode_id": metadata["episode_id"],
            "trial": evaluation.get("trial"),
            "outcome": footer["outcome"],
            "success": bool(validation["successful"]),
            "completion_time_s": round(elapsed, 3) if elapsed is not None else None,
            "final_position_error_m": round(position_error, 6) if position_error is not None else None,
            "final_lateral_error_m": round(lateral_error, 6) if lateral_error is not None else None,
            "ease_rating": rating.get("ease_rating"),
            "comment": rating.get("comment", ""),
            "reason": footer.get("reason", ""),
        })

    summary = {}
    for condition in CONDITIONS:
        trials = groups[condition]
        times = [x["completion_time_s"] for x in trials if x["completion_time_s"] is not None]
        errors = [x["final_position_error_m"] for x in trials if x["final_position_error_m"] is not None]
        ratings = [x["ease_rating"] for x in trials if x["ease_rating"] is not None]
        successes = sum(x["success"] for x in trials)
        summary[condition] = {
            "trials": len(trials), "successes": successes,
            "failures_or_interruptions": len(trials) - successes,
            "error_rate": round((len(trials) - successes) / len(trials), 3) if trials else None,
            "mean_completion_time_s": round(sum(times) / len(times), 3) if times else None,
            "mean_final_position_error_m": round(sum(errors) / len(errors), 6) if errors else None,
            "mean_ease_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
        }
    report = {
        "directory": str(directory),
        "limitation": "Small pilot; descriptive results only, not a conclusive statistical comparison.",
        "conditions": summary,
        "trials": [trial for condition in CONDITIONS for trial in groups[condition]],
        "excluded_trials": excluded,
    }
    _json(output_directory / "report.json", report)
    lines = [
        "# Teleoperation evaluation report", "",
        "| Condition | Trials | Successes | Failures / interruptions | Error rate | Mean time (s) | Mean final error (m) | Mean ease (1–5) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        row = summary[condition]
        cells = [condition, row["trials"], row["successes"], row["failures_or_interruptions"],
                 row["error_rate"], row["mean_completion_time_s"],
                 row["mean_final_position_error_m"], row["mean_ease_rating"]]
        lines.append("| " + " | ".join("—" if value is None else str(value) for value in cells) + " |")
    lines.extend(["", report["limitation"], "", "## Trial details", "",
                  "| # | Condition | Episode | Outcome | Time (s) | Final error (m) | Ease | Reason / comment |",
                  "|---:|---|---|---|---:|---:|---:|---|"])
    for trial in report["trials"]:
        note = "; ".join(x for x in (trial["reason"], trial["comment"]) if x).replace("|", "\\|")
        cells = [trial["trial"] or "—", trial["condition"], trial["episode_id"], trial["outcome"],
                 trial["completion_time_s"], trial["final_position_error_m"], trial["ease_rating"], note]
        lines.append("| " + " | ".join(str(value) if value is not None else "—" for value in cells) + " |")
    if excluded:
        lines.extend(["", "## Excluded attempts", ""])
        for trial in excluded:
            lines.append(f"- Trial {trial['trial']} ({trial['episode_id']}): {trial['outcome']}; {trial['reason']}")
    (output_directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, default_count in (("practice", 2), ("run", 20)):
        command = sub.add_parser(name, help="Run randomized teleoperation trials")
        command.add_argument("--operator", default="Graeme")
        command.add_argument("--trials", type=int, default=default_count)
        command.add_argument("--seed", type=int)
        command.add_argument("--directory", type=Path)
        command.add_argument("--force-feedback", action="store_true")
    resume_parser = sub.add_parser("resume", help="Continue unfinished trials in an existing run")
    resume_parser.add_argument("directory", type=Path)
    resume_parser.add_argument("--force-feedback", action="store_true")
    report_parser = sub.add_parser("report", help="Summarize recorded evaluation trials")
    report_parser.add_argument("directory", type=Path)
    report_parser.add_argument("--output", type=Path,
                               help="Report destination (default: report/evaluation/<run-folder>)")
    args = parser.parse_args(argv)

    if args.command == "report":
        report = make_report(args.directory, args.output)
        print(json.dumps(report["conditions"], indent=2))
        output = args.output or ROOT / "report" / "evaluation" / args.directory.name
        print(f"Reports: {output / 'report.md'} and {output / 'report.json'}")
        return 0

    if args.command == "practice" and args.trials > 2:
        parser.error("Practice mode is limited to two trials; use 'run' for the full evaluation.")
    directory = args.directory or ROOT / "data" / "evaluation" / (
        f"{args.command}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    directory = directory.resolve()
    if args.command == "resume":
        protocol = json.loads((directory / "protocol.json").read_text(encoding="utf8"))
        saved = saved_trials(directory)
        remaining = [i for i in range(1, len(protocol["trial_order"]) + 1) if i not in saved]
        print(f"Saved {len(saved)}/{len(protocol['trial_order'])} trials; {len(remaining)} remaining.", flush=True)
        if saved:
            args.force_feedback |= saved[max(saved)]["teleop_settings"].get("force_feedback", False)
    else:
        directory.mkdir(parents=True, exist_ok=False)
        create_protocol(directory, args.operator, args.trials, args.seed)
        print(f"Prepared {args.trials} trials in randomized, paired configurations.", flush=True)
    print(f"Evaluation folder: {directory}", flush=True)
    command = [sys.executable, str(ROOT / "run_project.py"),
               "--evaluation-protocol", str(directory / "protocol.json")]
    if args.force_feedback:
        command.append("--force-feedback")
    try:
        return subprocess.call(command, cwd=ROOT)
    finally:
        print(f"To summarize later: {sys.executable} {ROOT / 'src/intent_preserving_teleop/evaluation.py'} report {directory}")


if __name__ == "__main__":
    raise SystemExit(main())
