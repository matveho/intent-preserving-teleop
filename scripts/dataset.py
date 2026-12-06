#!/usr/bin/env python3
"""Validate wall recordings or create an 80/20 demonstration split."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from intent_preserving_teleop.data import make_split, validate_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "split"])
    parser.add_argument("--episodes", type=Path, default=ROOT / "data/episodes")
    parser.add_argument("--output", type=Path, default=ROOT / "data/splits/wall.json")
    args = parser.parse_args()
    if args.command == "split":
        result = make_split(args.episodes, args.output)
        print(f"{len(result['train'])} train, {len(result['validation'])} validation: {args.output}")
    else:
        reports = [validate_episode(p) for p in sorted(args.episodes.glob("*.jsonl*"))]
        print(json.dumps(reports, indent=2))
        if any(not r["valid"] for r in reports):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
