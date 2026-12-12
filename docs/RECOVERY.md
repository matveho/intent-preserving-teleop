# Restore Project PHANTOM

Use Ubuntu 24.04 on x86_64 with Python 3.12. A shallow clone skips the [recovery branch](https://github.com/matveho/intent-preserving-teleop/tree/recovery-v1/recovery). A full clone downloads the archives and can restore them offline.

```bash
git clone --depth 1 https://github.com/matveho/intent-preserving-teleop.git
cd intent-preserving-teleop
python3 scripts/restore.py --all
```

Omit `--all` for just the deployed ACT, two MLPs and Kinova Gen3 model (30 MiB). The full restore downloads 64.4 MiB and needs about 380 MiB on disk. The script checks SHA256 before extraction and stops if an existing file differs. Keep the archives on `recovery-v1` even after restoring.

## Run without hardware

Run from the project root. Install `python3-venv` and `python3-tk` if missing. The replay uses the archived evaluation simulator and requires the full restore.

```bash
python3 -m venv "$HOME/environments/intent-training"
py="$HOME/environments/intent-training/bin/python"
"$py" -m pip install -r requirements.txt PyYAML torch==2.7.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
campaign=runs/campaign-20261205T221558
"$py" "$campaign/replay.py" --headless
```

Seed 1501 should report `SUCCESS`. Omit `--headless` to watch. For the original CUDA environment, use `"$py" -m pip install -r requirements-training.txt PyYAML` in place of the CPU install. The exact training package versions are in `$campaign/deliverables/environment.json`.

## Reproduce the experiment

The original 40 training and 10 validation recordings are in `$campaign/snapshot/data/episodes`. Their split and hashes are in `snapshot/data/splits/wall.json` under the campaign directory. The checkpoints in `frozen/models` include their normalization parameters. Training outputs go to separate directories.

```bash
"$py" scripts/train_policy.py
"$py" src/intent_preserving_teleop/evaluation.py report data/evaluation/run-20261207-164124 --output runs/pilot-report
```

The current trainer stops at the deployed steps of 7000 for ACT and 6000 for each MLP. To reproduce the original 25000 step runs instead, use `"$py" "$campaign/retrain.py" --policy human --execute`. Omit `--execute` to print the commands. Use the restored weights for exact inference.

The archive also contains the frozen evaluation protocol, seeds, recovery states, original benchmark source, per-trial results and figure scripts in `runs/report-capture`. It excludes videos, unused checkpoints, generated teacher trajectories and practice logs.

## Connect the PHANToM Omni

Use the FireWire Omni with serial `10429000026`. The project launcher selects the bundled calibration and checks the device GUID. Install ROS 2 Jazzy and the workstation dependencies in [PHANTOM.md sections 5 and 6](PHANTOM.md#5-install-ros-2). Use the system Python for the ROS build.

On a fresh workstation the legacy OpenHaptics library needs `libtinfo5` and `libncurses5`. These commands download only those packages from Ubuntu Jammy using temporary package lists. Run in Bash from the project root with admin access for installation.

```bash
(
  set -e
  cd "$(mktemp -d)"
  sudo apt install unzip libxm4 libraw1394-dev
  mkdir -p lists/partial cache/archives/partial
  echo 'deb [arch=amd64] https://archive.ubuntu.com/ubuntu jammy-updates universe' > jammy.list
  jammy=(apt-get -o "Dir::Etc::sourcelist=$PWD/jammy.list" -o Dir::Etc::sourceparts=- -o "Dir::State::lists=$PWD/lists" -o "Dir::Cache=$PWD/cache")
  "${jammy[@]}" update
  "${jammy[@]}" download libtinfo5/jammy-updates libncurses5/jammy-updates
  sudo apt install ./libtinfo5_*.deb ./libncurses5_*.deb
  git clone https://github.com/jhu-cisst-external/phantom-omni-1394-drivers.git
  cd phantom-omni-1394-drivers
  git checkout 46f14cb2b8d98716a3eb6e6a9ff1992c4f149824
  sudo ./install-omni-drivers.sh
  sudo usermod -aG plugdev "$USER"
)
```

Log out and back in after joining `plugdev`, then reconnect the Omni. Check device permissions as described in [section 3](PHANTOM.md#3-verify-firewire-detection--permissions). Use the pinned ROS sources and both local patches for the driver build.

```bash
ws="$HOME/environments/phantom-ros-build-check"
mkdir -p "$ws/src"
vcs import "$ws/src" < configs/phantom.repos
bash scripts/fix_phantom_build.sh "$ws"
git -C "$ws/src/cisst-saw/sawSensablePhantom" apply "$PWD/scripts/patches/sawSensablePhantom-force-watchdog.patch"
source /opt/ros/jazzy/setup.bash
(cd "$ws" && colcon build --symlink-install --packages-up-to sensable_phantom --cmake-args -DCMAKE_BUILD_TYPE=Release)
python3 run_project.py --check
python3 run_project.py
```
