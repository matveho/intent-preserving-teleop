#!/usr/bin/env bash

# rebuild with a 100 ms force timeout and 0.8 newton cap
set -euo pipefail
workspace="${1:-$HOME/environments/phantom-ros-build-check}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
phantom_source="$workspace/src/cisst-saw/sawSensablePhantom"
patch_file="$script_dir/patches/sawSensablePhantom-force-watchdog.patch"

if pgrep -f '/sensable_phantom( |$)' >/dev/null; then
    echo "Close the PHANToM application before rebuilding its driver." >&2
    exit 1
fi
if git -C "$phantom_source" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo "Force watchdog patch already applied."
else
    git -C "$phantom_source" apply --check "$patch_file"
    git -C "$phantom_source" apply "$patch_file"
fi
set +u
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
set -u
cd "$workspace"
colcon build --packages-select sawSensablePhantomCore sensable_phantom \
    --allow-overriding sawSensablePhantomCore --cmake-args -DCMAKE_BUILD_TYPE=Release
