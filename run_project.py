#!/usr/bin/env python3

"""Start Project PHANTOM, its device driver and the unified collection/testing UI."""

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOME_DIR = Path.home()
WORKSPACE = Path(
    os.environ.get("PHANTOM_ROS_WORKSPACE", HOME_DIR / "environments/phantom-ros-build-check")
)
CONFIG = ROOT / "configs/phantom/10429000026"


# forward driver output to the project log
def relay_driver_output(stream):
    for line in stream:
        print(line, end="", flush=True)
    stream.close()


# start the driver and project ui
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check setup without opening windows.")
    parser.add_argument("--evaluation-protocol", type=Path, help="Run a prepared evaluation.")
    parser.add_argument("--force-feedback", action="store_true", help="Enable feedback during evaluation.")
    args = parser.parse_args()
    ros_setup = Path("/opt/ros/jazzy/setup.bash")
    overlay = WORKSPACE / "install/setup.bash"
    driver = WORKSPACE / "install/sensable_phantom/lib/sensable_phantom/sensable_phantom"
    python = Path(os.environ.get("INTENT_TRAINING_PYTHON", HOME_DIR / "environments/intent-training/bin/python"))
    # load ros paths independently of vscode
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" && source "$2" && env -0',
            "ros-environment",
            str(ros_setup),
            str(overlay),
        ],
        check=True,
        capture_output=True,
    )
    env = dict(item.decode().split("=", 1) for item in result.stdout.split(b"\0") if b"=" in item)
    env["PHANTOM_CONFIG_FILES"] = str(CONFIG)
    env["FASTDDS_BUILTIN_TRANSPORTS"] = "UDPv4"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env.pop("SESSION_MANAGER", None)
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    # enable forces only with the patched driver
    force_check = subprocess.run(
        [
            str(python),
            "-c",
            "import ctypes; lib=ctypes.CDLL('libsawSensablePhantom.so'); lib.phantom_cf_watchdog_version.restype=ctypes.c_char_p; assert lib.phantom_cf_watchdog_version()==b'100ms-0.8N-v2'",
        ],
        env=env,
        cwd=logs,
        capture_output=True,
    )
    force_feedback = force_check.returncode == 0 and (not args.evaluation_protocol or args.force_feedback)
    devices = [
        p.parent
        for p in Path("/sys/bus/firewire/devices").glob("fw*/vendor")
        if p.read_text().strip() == "0x000b99"
    ]
    if not devices:
        raise RuntimeError(
            "PHANToM not detected. Power it on and reconnect FireWire, then press Run again."
        )
    expected = [
        p for p in devices if p.joinpath("guid").read_text().strip().lower() == "0x000b990080a74034"
    ]
    if not expected:
        raise RuntimeError(
            "Connected PHANToM does not match the bundled serial 10429000026 configuration."
        )
    device_access = any(os.access("/dev/" + p.name, os.R_OK | os.W_OK) for p in expected)
    running_driver = False
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            command = (proc / "cmdline").read_bytes().split(b"\0")
            name = Path(os.fsdecode(command[0])).name
            if not args.check and str(ROOT / "scripts/run_teleop.py").encode() in command:
                if args.evaluation_protocol:
                    raise RuntimeError("Close the current project window before starting evaluation.")
                print("Project is already running; bringing MuJoCo forward.", flush=True)
                subprocess.run(
                    [str(python), "-c", "import sys; sys.path.insert(0, sys.argv[1]); from intent_preserving_teleop.operator_ui import foreground_viewer; foreground_viewer()", str(ROOT / "src")],
                    env=env, check=True,
                )
                return
            if name == "sawSensablePhantomQtExample":
                raise RuntimeError("Close the standalone PHANToM example before starting the project.")
            if name == "sensable_phantom":
                config_path = Path(os.fsdecode(command[command.index(b"-j") + 1]))
                if config_path.read_bytes() != (CONFIG / "sawSensablePhantom.json").read_bytes() or (config_path.parent / "PHANToM1.ini").read_bytes() != (CONFIG / "PHANToM1.ini").read_bytes():
                    raise RuntimeError("A different PHANToM configuration is already running.")
                running_driver = True
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    password = None
    if not device_access and not running_driver:
        password_path = HOME_DIR / ".config/intent-preserving-teleop/phantom-password"
        password = password_path.read_text().rstrip("\r\n") + "\n"
    else:
        print("Device and configuration OK." + (" Reusing the running driver." if running_driver else ""), flush=True)
    if args.check:
        subprocess.run([str(python), "-c",
                "import sys; sys.path.insert(0, sys.argv[1] + '/src'); from intent_preserving_teleop.shared_control import SharedControl; print('Policy verified:', SharedControl(sys.argv[1]).label)",
            str(ROOT)], env=env, check=True)
        return
    children = []
    driver_process = None
    bundle = None
    display_granted = False

    # route termination through normal cleanup
    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        if not running_driver:
            driver_command = [str(driver), "-j", str(CONFIG / "sawSensablePhantom.json")]
            if not device_access:
                # share the driver build and config
                bundle = tempfile.TemporaryDirectory(prefix="phantom-driver-", dir="/tmp")
                runtime = Path(bundle.name)
                shutil.copytree(WORKSPACE / "install", runtime / "install", symlinks=False)
                shutil.copytree(CONFIG, runtime / "config", symlinks=False)
                for directory, _, files in os.walk(runtime):
                    os.chmod(directory, 0o755)
                    for name in files:
                        path = Path(directory) / name
                        mode = path.stat().st_mode
                        path.chmod(mode | 0o444 | (0o111 if mode & 0o111 else 0))
                grants = subprocess.run(["xhost"], env=env, text=True, capture_output=True, check=True).stdout
                display_granted = "SI:localuser:phantom" not in grants
                if display_granted:
                    subprocess.run(["xhost", "+SI:localuser:phantom"], env=env, check=True)
                driver_script = (
                    "source /opt/ros/jazzy/setup.bash && source " + shlex.quote(str(runtime / "install/local_setup.bash"))
                    + " && export PHANTOM_CONFIG_FILES=" + shlex.quote(str(runtime / "config"))
                    + " FASTDDS_BUILTIN_TRANSPORTS=UDPv4 && unset XAUTHORITY XDG_RUNTIME_DIR SESSION_MANAGER QT_QPA_PLATFORM"
                    + " && driver_log_dir=$(mktemp -d /tmp/phantom-driver-logs-XXXXXX) && cd \"$driver_log_dir\""
                    + " && printf '%s\\n' PHANTOM_DRIVER_AUTHENTICATED && exec "
                    + shlex.quote(str(runtime / "install/sensable_phantom/lib/sensable_phantom/sensable_phantom"))
                    + " -j " + shlex.quote(str(runtime / "config/sawSensablePhantom.json"))
                )
                driver_command = ["su", "phantom", "-s", "/bin/bash", "-c", driver_script]
            driver_process = subprocess.Popen(
                driver_command, env=env, cwd=logs, start_new_session=True,
                stdin=subprocess.PIPE if password is not None else None,
                stdout=subprocess.PIPE if not device_access else None, text=True,
            )
            children.append(driver_process)
            if password is not None:
                driver_process.stdin.write(password)
                driver_process.stdin.close()
                password = None
            if not device_access:
                # wait for driver authentication
                for line in driver_process.stdout:
                    if line.strip() == "PHANTOM_DRIVER_AUTHENTICATED":
                        break
                    print(line, end="", flush=True)
                else:
                    driver_process.wait()
                    raise RuntimeError(
                        f"PHANToM driver login failed. Update {password_path}."
                    )
                threading.Thread(
                    target=relay_driver_output, args=(driver_process.stdout,), daemon=True,
                ).start()
                print("PHANToM driver login succeeded; opening the simulator.", flush=True)
        viewer_command = [
            str(python),
            str(ROOT / "scripts/run_teleop.py"),
        ]
        if args.evaluation_protocol:
            protocol = args.evaluation_protocol.resolve()
            operator = json.loads(protocol.read_text(encoding="utf8"))["operator"]
            viewer_command += ["--evaluation-protocol", str(protocol),
                               "--episodes-dir", str(protocol.parent / "episodes"),
                               "--operator", operator]
        if force_feedback:
            viewer_command += ["--force-feedback"]
        children.append(subprocess.Popen(viewer_command, env=env, cwd=logs, start_new_session=True))
        while all(child.poll() is None for child in children):
            time.sleep(0.2)
        if children[-1].returncode:
            raise RuntimeError(f"Project exited with code {children[-1].returncode}. See logs/project.log.")
        if driver_process is not None and driver_process.poll() is not None:
            raise RuntimeError(
                f"PHANToM driver stopped (exit code {driver_process.returncode}). "
                "Check the driver messages above."
            )
    except KeyboardInterrupt:
        pass
    finally:
        # stop the viewer before the driver
        for child in reversed(children):
            for sig, timeout in ((signal.SIGINT, 3), (signal.SIGTERM, 2), (signal.SIGKILL, None)):
                if child.poll() is not None:
                    break
                os.killpg(child.pid, sig)
                try:
                    child.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    pass
        if bundle:
            bundle.cleanup()
        if display_granted:
            subprocess.run(["xhost", "-SI:localuser:phantom"], env=env, check=False)


if __name__ == "__main__":
    if any(flag in sys.argv for flag in ("--check", "--help", "-h")):
        main()
        sys.exit(0)
    log = ROOT / "logs/project.log"
    log.parent.mkdir(exist_ok=True)
    # keep detailed output in the log
    with os.fdopen(os.dup(2), "w") as terminal, log.open("a") as output:
        print("Starting Project PHANTOM.", file=terminal, flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(output.fileno(), 1)
        os.dup2(output.fileno(), 2)
        try:
            main()
        except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
            print(f"Cannot start: {error}\nLog: {log}", file=terminal, flush=True)
            sys.exit(1)
