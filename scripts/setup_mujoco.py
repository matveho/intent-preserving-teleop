#!/usr/bin/env python3
"""Install Python dependencies and fetch the Kinova model using the active environment."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# install dependencies and fetch the robot model
def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-r",
                    str(ROOT / "requirements-training.txt")], check=True)
    model = ROOT / "assets/mujoco_menagerie"
    if not (model / "kinova_gen3/gen3.xml").exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            "https://github.com/google-deepmind/mujoco_menagerie.git", str(model)], check=True)
        subprocess.run(["git", "sparse-checkout", "set", "kinova_gen3"], cwd=model, check=True)
    print(f"Ready: {model / 'kinova_gen3'}")


if __name__ == "__main__":
    main()
