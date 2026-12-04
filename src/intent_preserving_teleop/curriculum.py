"""Set wall-task difficulty and reserve evaluation seeds."""

from copy import deepcopy

PROFILES = ("easy", "standard", "varied", "robust")
DEVELOPMENT_SEEDS = tuple(range(1501, 1521))
FINAL_SEEDS = tuple(range(1701, 1721))
SHARED_EVALUATION_SEEDS = tuple(range(30000, 30020))
RESERVED_SEEDS = set(DEVELOPMENT_SEEDS + FINAL_SEEDS + SHARED_EVALUATION_SEEDS)


def apply_profile(config, name):
    if name not in PROFILES:
        raise ValueError(f"Unknown task profile: {name}")
    config = deepcopy(config)
    dr, sr = config.domain_randomization, config.sensor_realism
    dr.profile, dr.enabled = name, True
    dr.friction_range, dr.clearance_mm_range = (0.4, 0.4), (3.0, 3.0)
    dr.latency_steps_range, dr.peg_start_tilt_rad = (0, 0), 0.0
    sr.joint_pos_noise_std_rad, sr.ee_pos_noise_std_m = 0.0, 0.0
    dr.hole_xy_range_m = (0.02, 0.02) if name == "easy" else (0.04, 0.04)
    dr.hole_yaw_range_rad = 0.1 if name == "easy" else 0.25
    dr.peg_start_xy_offset_m = (0.015, 0.015) if name == "easy" else (0.05, 0.05)
    dr.peg_start_z_offset_m = (0.025, 0.045) if name == "easy" else (0.04, 0.09)
    if name in ("varied", "robust"):
        dr.peg_start_tilt_rad = 0.08
        dr.friction_range = (0.3, 0.6)
        dr.clearance_mm_range = (2.5, 3.5)
    if name == "robust":
        dr.friction_range = (0.25, 0.75)
        dr.clearance_mm_range = (2.0, 3.5)
        dr.latency_steps_range = (0, 2)
        sr.joint_pos_noise_std_rad = 0.0003
        sr.ee_pos_noise_std_m = 0.0002
    return config
