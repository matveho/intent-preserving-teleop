#!/usr/bin/env python3
"""Restore the deployed wall policy and optionally its experiment records."""

import argparse
import hashlib
import io
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "c520c94f404f0f55cdd0d395bf43e0ec4a5656e8"
ARCHIVES = {
    "policy": "6cc40f2d9a13d553547981b05df3dcbd665587466e686db9b328d6724f42141a",
    "demonstrations": "7c2616c440f93473139c30f1fe403882435e610d091cf1b1c5c364aa260bd117",
    "evaluation": "c6f0b2a1526dc0db2abd32fa43820128415585bdeda657a4a756c475c3794d2d",
    "experiment": "61dae86a16645dcbf0fcf30d9ff01e035f38505b0ba794ab35a1d89e49837388",
}


def restore(name):
    path = f"recovery/{name}.tar.xz"
    print(f"Restoring {name}", flush=True)
    # full clones already have the recovery branch
    data = b""
    if (ROOT / ".git").exists():
        data = subprocess.run(
            ["git", "cat-file", "blob", f"{REVISION}:{path}"], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ).stdout
    if not data:
        url = f"https://raw.githubusercontent.com/matveho/intent-preserving-teleop/{REVISION}/{path}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != ARCHIVES[name]:
        raise SystemExit(f"Checksum mismatch for {path}")

    with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as archive:
        for member in archive:
            target = ROOT / member.name
            if target.exists():
                if target.read_bytes() != archive.extractfile(member).read():
                    raise SystemExit(f"Existing file differs, leaving it untouched: {target}")
            else:
                archive.extract(member, ROOT, filter="data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include training and evaluation data")
    args = parser.parse_args()
    for name in ARCHIVES if args.all else ["policy"]:
        restore(name)
    print("Restore complete")
