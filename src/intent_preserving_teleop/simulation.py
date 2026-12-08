"""Simulate Kinova wall insertion using bounded Cartesian commands and damped least-squares IK."""


from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import mujoco  # type: ignore
import numpy as np

from intent_preserving_teleop.schema import (
    DEFAULT_SIM_TIMESTEP,
    NUM_ARM_JOINTS,
    CartesianCommand,
    ContactState,
    EpisodeConfig,
    EpisodeStatus,
    Observation,
    RobotBackend,
    StepResult,
)

# home pose with arm forward and tool down
DEFAULT_HOME_QPOS = np.array([0.0, 0.35, 0.0, 1.55, 0.0, 1.24, 0.0], dtype=np.float64)

# joint limits with continuous joints bounded to ±2π
KINOVA_JOINT_LIMITS = np.array(
    [
        [-2.0 * np.pi, 2.0 * np.pi],  # joint 1 continuous
        [-2.24, 2.24],  # joint 2 ±128.9 degrees
        [-2.0 * np.pi, 2.0 * np.pi],  # joint 3 continuous
        [-2.57, 2.57],  # joint 4 ±147.8 degrees
        [-2.0 * np.pi, 2.0 * np.pi],  # joint 5 continuous
        [-2.09, 2.09],  # joint 6 ±120.3 degrees
        [-2.0 * np.pi, 2.0 * np.pi],  # joint 7 continuous
    ],
    dtype=np.float64,
)

# right wall opens toward (+y) and insertion follows (-y)
SIDE_WALL_THICKNESS_HALF = 0.010
SIDE_HOLE_NOMINAL_POS = (0.50, -0.28, 0.20)
SIDE_HOLE_BASE_QUAT = (float(np.sqrt(0.5)), -float(np.sqrt(0.5)), 0.0, 0.0)
SIDE_WALL_HALF_EXTENTS = (0.16, SIDE_WALL_THICKNESS_HALF, 0.15)

# wall positions relative to robot facing (+x)
# left (+y) right (-y) front (-x) back (+x)
# local (+z) points away from the wall
WALL_PLACEMENTS = {
    "left": {
        "pos": (0.52, 0.30, 0.20),
        "quat": (float(np.sqrt(0.5)), float(np.sqrt(0.5)), 0.0, 0.0),
        "half_extents": (0.16, SIDE_WALL_THICKNESS_HALF, 0.15),
    },
    "front": {
        "pos": (0.30, 0.0, 0.20),
        "quat": (float(np.sqrt(0.5)), 0.0, float(np.sqrt(0.5)), 0.0),
        "half_extents": (SIDE_WALL_THICKNESS_HALF, 0.16, 0.15),
    },
    "back": {
        "pos": (0.76, 0.0, 0.20),
        "quat": (float(np.sqrt(0.5)), 0.0, -float(np.sqrt(0.5)), 0.0),
        "half_extents": (SIDE_WALL_THICKNESS_HALF, 0.16, 0.15),
    },
    "right": {
        "pos": (0.50, -0.28, 0.20),
        "quat": (float(np.sqrt(0.5)), -float(np.sqrt(0.5)), 0.0, 0.0),
        "half_extents": (0.16, SIDE_WALL_THICKNESS_HALF, 0.15),
    },
}

def _quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = quat_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a * b for [w, x, y, z] quaternions."""
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return out


def _hole_quat(base_quat: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Base hole orientation followed by a yaw about the hole's own entry axis."""
    q_yaw = np.array([np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)], dtype=np.float64)
    return _quat_mul(base_quat, q_yaw)


def _find_tool_body(root: ET.Element) -> ET.Element:
    """Locate the terminal link body (the body that owns joint_7) in gen3.xml."""
    for body in root.iter("body"):
        for jnt in body.findall("joint"):
            if jnt.get("name") in ("joint_7", "actuator7"):
                return body
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("gen3.xml is missing <worldbody>.")
    bodies = list(worldbody.iter("body"))
    if not bodies:
        raise ValueError("No <body> elements found in gen3.xml.")
    return bodies[-1]


def _detect_flange_transform(tool_body: ET.Element) -> Tuple[str, float]:
    """Return (flange position string, outward-axis sign along the body's Z).

    The site's own ``quat`` is deliberately ignored: applying it to the peg
    mount *and* flipping the peg along Z can double-flip the peg so it points
    back into the wrist. Instead the peg axis is built explicitly in
    ``build_peg_in_hole_xml`` and verified in ``_build_model``.
    """
    for site in tool_body.findall("site"):
        pos_str = site.get("pos", "0 0 -0.0615")
        vals = [float(v) for v in pos_str.split()]
        z_sign = -1.0 if len(vals) >= 3 and vals[2] < 0 else 1.0
        return pos_str, z_sign
    # flange points along (-z)
    return "0 0 -0.0615", -1.0


def _add_hole_assembly(
    parent: ET.Element,
    prefix: str,
    pos: Tuple[float, float, float],
    quat_wxyz: Tuple[float, float, float, float],
    peg_radius: float,
    clearance_m: float,
    hole_depth: float,
) -> None:
    """Add an octagonal primitive-box hole (body + walls + bottom + sites).

    Names produced: ``{prefix}_body``, ``{prefix}_wall_{i}``,
    ``{prefix}_bottom_plate``, ``{prefix}_entry``, ``{prefix}_bottom``.
    The hole's local +Z is the entry axis.
    """
    hx, hy, hz = pos
    qw, qx, qy, qz = quat_wxyz
    hole_body = ET.SubElement(
        parent,
        "body",
        {
            "name": f"{prefix}_body",
            "pos": f"{hx:.4f} {hy:.4f} {hz:.4f}",
            "quat": f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
        },
    )
    inner_r = peg_radius + clearance_m
    wall_thickness = 0.025
    wall_half_h = hole_depth / 2.0
    n_sides = 8
    half_seg_len = inner_r * np.tan(np.pi / n_sides) + wall_thickness * 0.45

    for i in range(n_sides):
        theta = i * (2.0 * np.pi / n_sides)
        r_mid = inner_r + wall_thickness / 2.0
        wx = r_mid * np.cos(theta)
        wy = r_mid * np.sin(theta)
        ET.SubElement(
            hole_body,
            "geom",
            {
                "name": f"{prefix}_wall_{i}",
                "type": "box",
                "pos": f"{wx:.5f} {wy:.5f} {wall_half_h:.5f}",
                "euler": f"0 0 {theta:.5f}",
                "size": f"{wall_thickness / 2.0:.5f} {half_seg_len:.5f} {wall_half_h:.5f}",
                "material": "hole_mat",
                "friction": "0.4 0.005 0.0001",
                "solref": "0.005 1.0",
                "solimp": "0.95 0.99 0.001",
                "condim": "4",
            },
        )
        # visual lining without collision
        ET.SubElement(
            hole_body,
            "geom",
            {
                "name": f"{prefix}_lining_{i}",
                "type": "box",
                "pos": f"{(inner_r - 0.00005) * np.cos(theta):.6f} "
                f"{(inner_r - 0.00005) * np.sin(theta):.6f} {(hole_depth + 0.008) / 2:.6f}",
                "euler": f"0 0 {theta:.5f}",
                "size": f"0.00005 {inner_r * np.tan(np.pi / n_sides):.6f} "
                f"{(hole_depth - 0.008) / 2:.6f}",
                "material": "hole_inner_mat",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0",
            },
        )

    ET.SubElement(
        hole_body,
        "geom",
        {
            "name": f"{prefix}_bottom_plate",
            "type": "cylinder",
            "pos": "0 0 0.004",
            "size": f"{inner_r + wall_thickness:.5f} 0.004",
            "material": "hole_mat",
            "condim": "3",
        },
    )
    ET.SubElement(
        hole_body,
        "geom",
        {
            "name": f"{prefix}_bottom_color",
            "type": "cylinder",
            "pos": "0 0 0.00805",
            "size": f"{inner_r / np.cos(np.pi / n_sides):.6f} 0.00005",
            "material": "hole_inner_mat",
            "contype": "0",
            "conaffinity": "0",
            "mass": "0",
        },
    )
    ET.SubElement(
        hole_body,
        "site",
        {
            "name": f"{prefix}_entry",
            "pos": f"0 0 {hole_depth:.5f}",
            "size": "0.004",
            "rgba": "0.1 0.9 0.2 0.8",
        },
    )
    ET.SubElement(
        hole_body,
        "site",
        {
            "name": f"{prefix}_bottom",
            "pos": "0 0 0.008",
            "size": "0.004",
            "rgba": "0.1 0.5 1.0 0.8",
        },
    )


def build_peg_in_hole_xml(
    kinova_dir: Path,
    peg_radius: float = 0.012,
    peg_length: float = 0.080,
    clearance_m: float = 0.003,
    hole_depth: float = 0.045,
    side_hole_pos: Tuple[float, float, float] = SIDE_HOLE_NOMINAL_POS,
    side_hole_quat: Tuple[float, float, float, float] = SIDE_HOLE_BASE_QUAT,
    side_wall_half_extents: Tuple[float, float, float] = SIDE_WALL_HALF_EXTENTS,
) -> str:
    """Build the Kinova arm, peg and wall fixture."""
    gen3_xml_path = (kinova_dir / "gen3.xml").resolve()
    if not gen3_xml_path.exists():
        raise FileNotFoundError(
            f"Kinova Gen3 XML not found at {gen3_xml_path}. "
            "Run `python scripts/setup_mujoco.py` first."
        )

    tree = ET.parse(gen3_xml_path)
    root = tree.getroot()
    root.set("model", "kinova_gen3_peg_in_hole")

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    meshdir = compiler.get("meshdir", "assets")
    abs_meshdir = (kinova_dir / meshdir).resolve()
    compiler.set("meshdir", str(abs_meshdir))

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", f"{DEFAULT_SIM_TIMESTEP}")
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    option.set("impratio", "10")

    # bound gravity compensation by actuator limits
    for body in root.iter("body"):
        body.set("gravcomp", "1")
    for jnt in root.iter("joint"):
        jname = jnt.get("name", "")
        if jname.startswith("joint_"):
            jnt.set("actuatorgravcomp", "true")
            jnt.set("actuatorfrcrange", "-105 105" if int(jname.split("_")[1]) <= 4 else "-52 52")
            if jnt.get("armature") is None:
                jnt.set("armature", "0.1")
            if jnt.get("damping") is None:
                jnt.set("damping", "1.0")

    actuator_elem = root.find("actuator")
    if actuator_elem is not None:
        for act in list(actuator_elem):
            jname = act.get("joint", "")
            if jname in ("joint_1", "joint_3", "joint_5", "joint_7"):
                act.set("ctrllimited", "true")
                act.set("ctrlrange", "-6.283185 6.283185")

    # exclude peg contact with adjacent wrist links
    existing_bodies = {b.get("name", "") for b in root.iter("body")}
    contact_elem = root.find("contact")
    if contact_elem is None:
        contact_elem = ET.SubElement(root, "contact")

    for b1, b2 in [
        ("base_link", "shoulder_link"),
        ("peg_body", "bracelet_link"),
        ("peg_body", "spherical_wrist_2_link"),
        ("peg_body", "spherical_wrist_1_link"),
        ("peg_body", "forearm_link"),
    ]:
        if (b1 == "peg_body" or b1 in existing_bodies) and (
            b2 == "peg_body" or b2 in existing_bodies
        ):
            ET.SubElement(contact_elem, "exclude", {"body1": b1, "body2": b2})

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "grid_tex",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.88 0.89 0.91",
            "rgb2": "0.78 0.80 0.83",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "grid_mat", "texture": "grid_tex", "texrepeat": "6 6", "reflectance": "0.1"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "peg_mat", "rgba": "0.85 0.25 0.18 0.65", "specular": "0.4", "shininess": "0.3"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "hole_mat", "rgba": "0.20 0.45 0.72 1.0", "specular": "0.3", "shininess": "0.2"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "hole_inner_mat", "rgba": "1.0 0.78 0.25 1.0", "specular": "0.1", "emission": "0.2"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "table_mat", "rgba": "0.62 0.56 0.48 1.0", "specular": "0.1"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "wall_mat", "rgba": "0.55 0.58 0.62 1.0", "specular": "0.1"},
    )

    # local (+z) follows the flange axis

    tool_body = _find_tool_body(root)
    flange_pos, z_sign = _detect_flange_transform(tool_body)
    peg_attrs: Dict[str, str] = {"name": "peg_body", "pos": flange_pos}
    if z_sign < 0:
        peg_attrs["quat"] = "0 1 0 0"
    peg_mount = ET.SubElement(tool_body, "body", peg_attrs)

    ET.SubElement(
        peg_mount,
        "geom",
        {
            "name": "peg_geom",
            "type": "cylinder",
            "size": f"{peg_radius:.5f} {peg_length / 2.0:.5f}",
            "pos": f"0 0 {peg_length / 2.0:.5f}",
            "material": "peg_mat",
            "mass": "0.12",
            "friction": "0.4 0.005 0.0001",
            "solref": "0.005 1.0",
            "solimp": "0.95 0.99 0.001",
            "condim": "4",
        },
    )
    ET.SubElement(
        peg_mount,
        "site",
        {
            "name": "peg_tip",
            "pos": f"0 0 {peg_length:.5f}",
            "size": "0.004",
            "rgba": "1 0.9 0 0.8",
        },
    )
    ET.SubElement(
        tool_body,
        "camera",
        {
            "name": "wrist_cam",
            "pos": f"0.06 0.0 {z_sign * 0.02:.4f}",
            "xyaxes": "0 1 0 -0.25 0 0.97" if z_sign < 0 else "0 1 0 0.25 0 -0.97",
            "fovy": "58",
        },
    )

    worldbody = root.find("worldbody")
    assert worldbody is not None

    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "key_light",
            "pos": "0.6 -0.5 1.4",
            "dir": "-0.2 0.2 -1.0",
            "diffuse": "0.85 0.85 0.82",
            "specular": "0.3 0.3 0.3",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "fill_light",
            "pos": "-0.4 0.6 1.2",
            "dir": "0.3 -0.3 -1.0",
            "diffuse": "0.35 0.35 0.40",
        },
    )

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "pos": "0 0 -0.02",
            "size": "2 2 0.05",
            "material": "grid_mat",
            "condim": "3",
        },
    )

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "work_table",
            "type": "box",
            "pos": "0.52 0.0 0.025",
            "size": "0.26 0.36 0.025",
            "material": "table_mat",
            "condim": "3",
        },
    )

    sx, sy, sz = side_hole_pos
    hole_quat = side_hole_quat
    wall_hx, wall_hy, wall_hz = side_wall_half_extents
    wall_axis = _quat_to_rotmat(np.asarray(hole_quat, dtype=np.float64))[:, 2]
    wall_center = np.array([sx, sy, sz]) - wall_axis * SIDE_WALL_THICKNESS_HALF
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "side_wall",
            "type": "box",
            "pos": " ".join(f"{v:.4f}" for v in wall_center),
            "size": f"{wall_hx:.4f} {wall_hy:.4f} {wall_hz:.4f}",
            "material": "wall_mat",
            "condim": "3",
        },
    )
    _add_hole_assembly(
        worldbody,
        prefix="side_hole",
        pos=(sx, sy, sz),
        quat_wxyz=hole_quat,
        peg_radius=peg_radius,
        clearance_m=clearance_m,
        hole_depth=hole_depth,
    )

    sensor_elem = root.find("sensor")
    for body in root.iter("body"):
        if body.get("name") == "peg_body":
            body.set("gravcomp", "1")
    if sensor_elem is None:
        sensor_elem = ET.SubElement(root, "sensor")
    ET.SubElement(sensor_elem, "force", {"name": "peg_force", "site": "peg_tip"})
    ET.SubElement(sensor_elem, "torque", {"name": "peg_torque", "site": "peg_tip"})

    return ET.tostring(root, encoding="unicode")


class KinovaPegInHoleEnv(RobotBackend):
    """MuJoCo Kinova wall-insertion environment."""

    def __init__(
        self,
        kinova_dir: Path | str | None = None,
        config: Optional[EpisodeConfig] = None,
        peg_radius: float = 0.012,
        peg_length: float = 0.080,
        hole_depth: float = 0.045,
        dls_damping: float = 0.04,
        nullspace_gain: float = 0.5,
    ) -> None:
        self.config = config or EpisodeConfig()
        self._set_wall_placement(self.config.domain_randomization.wall_position)

        if kinova_dir is None:
            # resolve model path independently of working directory
            here = Path(__file__).resolve()
            candidates = [
                here.parents[2] / "assets" / "mujoco_menagerie" / "kinova_gen3",
                here.parents[2] / "scripts" / "assets" / "mujoco_menagerie" / "kinova_gen3",
                Path(
                    os.environ.get(
                        "PHANTOM_MUJOCO_ENV", Path.home() / "environments/phantom-mujoco"
                    )
                )
                / "assets/mujoco_menagerie/kinova_gen3",
            ]
            kinova_dir = next((p for p in candidates if (p / "gen3.xml").exists()), candidates[0])
        self.kinova_dir = Path(kinova_dir)
        self.peg_radius = peg_radius
        self.peg_length = peg_length
        self.hole_depth = hole_depth
        self.dls_damping = dls_damping
        self.nullspace_gain = nullspace_gain

        self.active_hole = "side"
        self._nominal_side_hole_pos = np.array(self._wall_params["pos"], dtype=np.float64)
        self._rng = np.random.default_rng(self.config.seed)
        self.xml_str: str = ""

        self._build_model(
            clearance_m=self.config.domain_randomization.clearance_mm_range[0] / 1000.0
        )
        self._init_episode_buffers()

    def _build_model(self, clearance_m: float) -> None:
        self.xml_str = build_peg_in_hole_xml(
            kinova_dir=self.kinova_dir,
            peg_radius=self.peg_radius,
            peg_length=self.peg_length,
            clearance_m=clearance_m,
            hole_depth=self.hole_depth,
            side_hole_pos=tuple(self._nominal_side_hole_pos),  # type: ignore[arg-type]
            side_hole_quat=self._wall_params["quat"],  # type: ignore[arg-type]
            side_wall_half_extents=self._wall_params["half_extents"],  # type: ignore[arg-type]
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        self.data = mujoco.MjData(self.model)

        self.joint_names = [f"joint_{i}" for i in range(1, NUM_ARM_JOINTS + 1)]
        self.joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names],
            dtype=np.int32,
        )

        self.qpos_ids = np.array(
            [self.model.jnt_qposadr[j] for j in self.joint_ids], dtype=np.int32
        )
        self.dof_ids = np.array([self.model.jnt_dofadr[j] for j in self.joint_ids], dtype=np.int32)

        self.actuator_ids = np.full(NUM_ARM_JOINTS, -1, dtype=np.int32)
        for act_id in range(self.model.nu):
            trnid = self.model.actuator_trnid[act_id, 0]
            matches = np.where(self.joint_ids == trnid)[0]
            if len(matches) == 1:
                self.actuator_ids[matches[0]] = act_id

        self.peg_tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_tip")
        self.peg_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom")
        self.table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "work_table")
        self.side_wall_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "side_wall"
        )
        self.obstacle_geom_ids = {g for g in (self.table_geom_id, self.side_wall_geom_id) if g >= 0}

        specs = {"side": ("side_hole", self._nominal_side_hole_pos,
                          np.array(self._wall_params["quat"], dtype=np.float64))}
        self._holes: Dict[str, Dict[str, Any]] = {}
        self.hole_geom_ids: set = set()
        for key, (prefix, nominal_pos, base_quat) in specs.items():
            gids = {
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_wall_{i}")
                for i in range(8)
            }
            bottom_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_bottom_plate"
            )
            gids.add(bottom_id)
            self._holes[key] = {
                "bottom_geom_id": bottom_id,
                "inner_radius": self.peg_radius + clearance_m,
                "body_id": mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_body"
                ),
                "entry_site_id": mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_entry"
                ),
                "geom_ids": gids,
                "nominal_pos": nominal_pos.copy(),
                "base_quat": base_quat,
            }
            self.hole_geom_ids |= gids
        self._select_hole(self.active_hole)

        self.force_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "peg_force"
        )
        self.torque_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "peg_torque"
        )
        self.key_light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "key_light")

        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)


    def _set_wall_placement(self, placement: str) -> None:
        self.wall_placement = placement
        self._wall_params = WALL_PLACEMENTS[placement]

    def _select_hole(self, key: str) -> None:
        self.active_hole = key
        self.hole_body_id = self._holes[key]["body_id"]
        self.hole_entry_site_id = self._holes[key]["entry_site_id"]

    def _init_episode_buffers(self) -> None:
        self._step_index = 0

        self._jam_steps = 0
        self._peak_contact_force = 0.0
        self._interval_obstacle_contact = False
        self._interval_bottom_contact = False
        self._noise_step = -1
        self._sensor_noise = (np.zeros(NUM_ARM_JOINTS), np.zeros(3))
        self._prev_twist = np.zeros(6, dtype=np.float64)
        self._filtered_twist = np.zeros(6, dtype=np.float64)
        self._cmd_queue: Deque[np.ndarray] = deque()
        self._q_target = DEFAULT_HOME_QPOS.copy()
        self.episode_params: Dict[str, Any] = {}

    def get_active_contacts(self) -> List[Tuple[str, str, float]]:
        """Return list of (geom1_name, geom2_name, force_N) for debugging."""
        contacts: List[Tuple[str, str, float]] = []
        c_force = np.zeros(6, dtype=np.float64)
        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1 = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1))
                or f"geom_{con.geom1}"
            )
            g2 = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2))
                or f"geom_{con.geom2}"
            )
            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            contacts.append((g1, g2, float(np.linalg.norm(c_force[:3]))))
        return contacts

    def reset(
        self,
        seed: Optional[int] = None,
        config: Optional[EpisodeConfig] = None,
    ) -> Observation:
        """Reset the wall task using a reproducible seed."""
        if config is not None:
            self.config = config
            placement = config.domain_randomization.wall_position
            if placement != self.wall_placement:
                self._set_wall_placement(placement)
                self._nominal_side_hole_pos = np.array(self._wall_params["pos"], dtype=np.float64)
                self._build_model(self.config.domain_randomization.clearance_mm_range[0] / 1000.0)
        active_seed = self.config.seed if seed is None else seed
        self.config.seed = int(active_seed)
        self._rng = np.random.default_rng(active_seed)
        dr = self.config.domain_randomization

        choice = "side"

        c_lo, c_hi = dr.clearance_mm_range
        clearance_m = (
            float(self._rng.uniform(c_lo, c_hi)) / 1000.0
            if (dr.enabled and c_hi > c_lo)
            else c_lo / 1000.0
        )
        if not np.isclose(clearance_m, getattr(self, "_clearance_m", -1.0)):
            self._build_model(clearance_m=clearance_m)
        self._clearance_m = clearance_m

        mujoco.mj_resetData(self.model, self.data)
        self._init_episode_buffers()
        self._select_hole(choice)

        # restore fixture before randomization
        for spec in self._holes.values():
            self.model.body_pos[spec["body_id"]] = spec["nominal_pos"]
            self.model.body_quat[spec["body_id"]] = spec["base_quat"]

        spec = self._holes[choice]
        hole_pos = spec["nominal_pos"].copy()
        hole_yaw = 0.0
        if dr.enabled:
            # sample within wall plane
            base_rot = _quat_to_rotmat(spec["base_quat"])
            hole_pos += base_rot[:, 0] * float(
                self._rng.uniform(-dr.hole_xy_range_m[0], dr.hole_xy_range_m[0])
            )
            hole_pos += base_rot[:, 1] * float(
                self._rng.uniform(-dr.hole_xy_range_m[1], dr.hole_xy_range_m[1])
            )
            hole_yaw = float(self._rng.uniform(-dr.hole_yaw_range_rad, dr.hole_yaw_range_rad))

        hole_quat = _hole_quat(spec["base_quat"], hole_yaw)
        self.model.body_pos[self.hole_body_id] = hole_pos
        self.model.body_quat[self.hole_body_id] = hole_quat

        friction = 0.4
        if dr.enabled:
            friction = float(self._rng.uniform(dr.friction_range[0], dr.friction_range[1]))
        self.model.geom_friction[self.peg_geom_id, 0] = friction
        for gid in self.hole_geom_ids:
            if gid >= 0:
                self.model.geom_friction[gid, 0] = friction

        light_pos = np.array([0.6, -0.5, 1.4], dtype=np.float64)
        light_diffuse = np.array([0.85, 0.85, 0.82], dtype=np.float64)
        self.data.qpos[self.qpos_ids] = DEFAULT_HOME_QPOS.copy()
        self.data.ctrl[self.actuator_ids] = DEFAULT_HOME_QPOS.copy()
        mujoco.mj_forward(self.model, self.data)

        # start outside the hole with peg pointing inward
        hole_R = _quat_to_rotmat(hole_quat)
        hole_x, hole_y, hole_axis = hole_R[:, 0], hole_R[:, 1], hole_R[:, 2]
        standoff = self.hole_depth + float(
            self._rng.uniform(dr.peg_start_z_offset_m[0], dr.peg_start_z_offset_m[1])
            if dr.enabled
            else np.mean(dr.peg_start_z_offset_m)
        )
        start_target = hole_pos + hole_axis * standoff
        if dr.enabled:
            start_target += hole_x * float(
                self._rng.uniform(-dr.peg_start_xy_offset_m[0], dr.peg_start_xy_offset_m[0])
            )
            start_target += hole_y * float(
                self._rng.uniform(-dr.peg_start_xy_offset_m[1], dr.peg_start_xy_offset_m[1])
            )

        start_axis = -hole_axis.copy()
        if dr.enabled and dr.peg_start_tilt_rad > 0:
            tilt = self._rng.uniform(-dr.peg_start_tilt_rad, dr.peg_start_tilt_rad, 2)
            start_axis += hole_x * np.tan(tilt[0]) + hole_y * np.tan(tilt[1])
            start_axis /= np.linalg.norm(start_axis)
        self._settle_to_start_pose(start_target, target_axis=start_axis)
        start_error = float(
            np.linalg.norm(self.data.site_xpos[self.peg_tip_site_id] - start_target)
        )
        if start_error > 0.005:
            raise ValueError(
                f"Unreachable reset for seed {active_seed}: {start_error * 1000:.1f} mm error"
            )

        lat_lo, lat_hi = dr.latency_steps_range
        latency_steps = (
            int(self._rng.integers(lat_lo, lat_hi + 1))
            if dr.enabled
            else self.config.control_limits.latency_steps
        )
        self._cmd_queue = deque([np.zeros(6, dtype=np.float64)] * latency_steps)

        self.episode_params = {
            "seed": active_seed,
            "active_hole": choice,
            "insertion_layout": "horizontal",
            "wall_position": self.wall_placement,
            "hole_pos": hole_pos.tolist(),
            "hole_yaw_rad": hole_yaw,
            "start_target_pos": start_target.tolist(),
            "start_axis": start_axis.tolist(),
            "reset_error_m": start_error,
            "profile": dr.profile,
            "hole_quat": hole_quat.tolist(),
            "sensor_realism": vars(self.config.sensor_realism).copy(),
            "friction": friction,
            "clearance_m": clearance_m,
            "latency_steps": latency_steps,
            "light_pos": light_pos.tolist(),
            "light_diffuse": light_diffuse.tolist(),
        }
        return self.get_observation()

    def _settle_to_start_pose(
        self,
        target_pos: np.ndarray,
        target_axis: np.ndarray,
        iters: int = 300,
        pos_tol: float = 1e-3,
        ang_tol: float = 1e-2,
    ) -> None:
        """Kinematically move the peg tip to ``target_pos`` with its axis along ``target_axis``.

        Uses the full 6x7 Jacobian: position + peg-axis alignment (roll about
        the peg axis is free) with a nullspace pull toward DEFAULT_HOME_QPOS.
        This keeps the 7-DoF arm in a sane configuration instead of letting a
        position-only solve wander (e.g. joint_3 spinning to ~4.9 rad).
        """
        target_axis = np.asarray(target_axis, dtype=np.float64)
        target_axis = target_axis / np.linalg.norm(target_axis)
        lam2 = self.dls_damping**2

        for _ in range(iters):
            mujoco.mj_forward(self.model, self.data)
            cur_pos = self.data.site_xpos[self.peg_tip_site_id].copy()
            cur_axis = self.data.site_xmat[self.peg_tip_site_id].reshape(3, 3)[:, 2].copy()

            pos_err = target_pos - cur_pos
            rot_err = np.cross(cur_axis, target_axis)  # world frame axis rotation
            if np.linalg.norm(pos_err) < pos_tol and np.linalg.norm(rot_err) < ang_tol:
                break

            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.peg_tip_site_id)
            J = np.vstack([self._jacp[:, self.dof_ids], self._jacr[:, self.dof_ids]])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(6))

            q_cur = self.data.qpos[self.qpos_ids].copy()
            null_proj = np.eye(NUM_ARM_JOINTS) - J_pinv @ J
            err = np.concatenate([pos_err, rot_err])
            dq = J_pinv @ (0.5 * err) + null_proj @ (0.1 * (DEFAULT_HOME_QPOS - q_cur))
            dq = np.clip(dq, -0.1, 0.1)

            self.data.qpos[self.qpos_ids] = np.clip(
                q_cur + dq, KINOVA_JOINT_LIMITS[:, 0], KINOVA_JOINT_LIMITS[:, 1]
            )
            self.data.qvel[self.dof_ids] = 0.0

        self._q_target = self.data.qpos[self.qpos_ids].copy()
        self.data.ctrl[self.actuator_ids] = self._q_target.copy()
        mujoco.mj_forward(self.model, self.data)

    def _apply_control_constraints(self, command: CartesianCommand) -> np.ndarray:
        limits = self.config.control_limits
        dt = limits.control_dt

        if (
            command.mode not in ("twist", "delta_pose")
            or not np.isfinite(command.as_vector()).all()
        ):
            self.hold()
            raise ValueError("Invalid Cartesian command")

        if not command.clutch_engaged:
            self.hold()
            return np.zeros(6, dtype=np.float64)
        elif command.mode == "delta_pose":
            raw_twist = command.as_vector() / dt
        else:
            raw_twist = command.as_vector().copy()

        if limits.deadband_linear > 0.0 and np.linalg.norm(raw_twist[:3]) < limits.deadband_linear:
            raw_twist[:3] = 0.0
        if (
            limits.deadband_angular > 0.0
            and np.linalg.norm(raw_twist[3:]) < limits.deadband_angular
        ):
            raw_twist[3:] = 0.0

        if len(self._cmd_queue) > 0:
            self._cmd_queue.append(raw_twist)
            delayed_twist = self._cmd_queue.popleft()
        else:
            delayed_twist = raw_twist

        alpha = float(np.clip(limits.lpf_alpha, 0.01, 1.0))
        self._filtered_twist = alpha * delayed_twist + (1.0 - alpha) * self._filtered_twist
        twist = self._filtered_twist.copy()

        lin_norm = float(np.linalg.norm(twist[:3]))
        if lin_norm > limits.max_linear_vel:
            twist[:3] *= limits.max_linear_vel / lin_norm
        ang_norm = float(np.linalg.norm(twist[3:]))
        if ang_norm > limits.max_angular_vel:
            twist[3:] *= limits.max_angular_vel / ang_norm

        d_lin = twist[:3] - self._prev_twist[:3]
        max_d_lin = limits.max_linear_acc * dt
        d_lin_norm = float(np.linalg.norm(d_lin))
        if d_lin_norm > max_d_lin:
            twist[:3] = self._prev_twist[:3] + d_lin * (max_d_lin / d_lin_norm)

        d_ang = twist[3:] - self._prev_twist[3:]
        max_d_ang = limits.max_angular_acc * dt
        d_ang_norm = float(np.linalg.norm(d_ang))
        if d_ang_norm > max_d_ang:
            twist[3:] = self._prev_twist[3:] + d_ang * (max_d_ang / d_ang_norm)

        ee_pos = self.data.site_xpos[self.peg_tip_site_id]
        ws_min = np.asarray(limits.workspace_min, dtype=np.float64)
        ws_max = np.asarray(limits.workspace_max, dtype=np.float64)
        for axis in range(3):
            if ee_pos[axis] <= ws_min[axis] and twist[axis] < 0.0:
                twist[axis] = 0.0
            if ee_pos[axis] >= ws_max[axis] and twist[axis] > 0.0:
                twist[axis] = 0.0

        self._prev_twist = twist.copy()
        return twist

    def _solve_dls_ik_velocity(self, twist: np.ndarray) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.peg_tip_site_id)
        J = np.vstack([self._jacp[:, self.dof_ids], self._jacr[:, self.dof_ids]])

        jjt = J @ J.T + (self.dls_damping**2) * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(jjt)

        q_cur = self.data.qpos[self.qpos_ids]
        null_proj = np.eye(NUM_ARM_JOINTS) - J_pinv @ J
        q_dot_null = self.nullspace_gain * (DEFAULT_HOME_QPOS - q_cur)

        q_dot = J_pinv @ twist + null_proj @ q_dot_null
        max_jv = self.config.control_limits.max_joint_vel
        return np.clip(q_dot, -max_jv, max_jv)

    def step(self, command: CartesianCommand) -> StepResult:
        limits = self.config.control_limits
        dt = limits.control_dt
        n_substeps = max(1, int(round(dt / self.model.opt.timestep)))

        executed_twist = self._apply_control_constraints(command)
        q_dot = (
            self._solve_dls_ik_velocity(executed_twist)
            if command.clutch_engaged
            else np.zeros(NUM_ARM_JOINTS)
        )

        q = self.data.qpos[self.qpos_ids]
        lag = self._q_target - q
        lag[lag * q_dot < 0] = 0.0
        lag = np.clip(
            lag + q_dot * dt, -limits.max_joint_target_error_rad, limits.max_joint_target_error_rad
        )
        # bound target error during contact
        for jacobian, bound in (
            (self._jacp, limits.max_target_translation_error_m),
            (self._jacr, limits.max_target_rotation_error_rad),
        ):
            error = np.linalg.norm(jacobian[:, self.dof_ids] @ lag)
            if error > bound:
                lag *= bound / error
        self._q_target = np.clip(
            q + lag,
            KINOVA_JOINT_LIMITS[:, 0],
            KINOVA_JOINT_LIMITS[:, 1],
        )
        self.data.ctrl[self.actuator_ids] = self._q_target

        self._peak_contact_force = 0.0
        self._interval_obstacle_contact = False
        self._interval_bottom_contact = False
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)
            contact = self._read_contact_state()
            self._peak_contact_force = max(self._peak_contact_force, contact.total_contact_force_n)
            self._interval_obstacle_contact |= contact.table_collision
            self._interval_bottom_contact |= contact.peg_bottom_contact

        self._step_index += 1
        obs = self.get_observation()
        crit = self.config.success_criteria
        if (
            obs.contact.peg_hole_contact
            and obs.contact.total_contact_force_n >= crit.jam_force_threshold_n
            and np.linalg.norm(obs.ee_vel_linear) < 0.005
        ):
            self._jam_steps += 1
        else:
            self._jam_steps = 0
        obs.contact.is_jammed = self._jam_steps >= crit.jam_steps_threshold
        status, eval_info = self._evaluate_status(obs)
        done = status != EpisodeStatus.RUNNING
        eval_info["episode_params"] = self.episode_params
        eval_info["target_joint_error_rad"] = float(
            np.max(np.abs(self._q_target - self.data.qpos[self.qpos_ids]))
        )
        eval_info["obstacle_contact_during_step"] = self._interval_obstacle_contact

        return StepResult(
            observation=obs,
            executed_twist=executed_twist,
            status=status,
            done=done,
            info=eval_info,
        )

    def _read_contact_state(self) -> ContactState:
        num_peg_contacts = 0
        peg_hole_contact = False
        peg_bottom_contact = self._interval_bottom_contact
        table_collision = False
        peg_contact_force = 0.0
        c_force = np.zeros(6, dtype=np.float64)

        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            pair = {g1, g2}
            if self.peg_geom_id in pair:
                num_peg_contacts += 1
                mujoco.mj_contactForce(self.model, self.data, i, c_force)
                peg_contact_force += float(np.linalg.norm(c_force[:3]))
                if g1 in self.hole_geom_ids or g2 in self.hole_geom_ids:
                    peg_hole_contact = True
                if self._holes[self.active_hole]["bottom_geom_id"] in pair and con.dist <= 0:
                    peg_bottom_contact |= self._inside_bottom_contact(con.pos)
                # table and wall contacts are obstacles
                if pair & self.obstacle_geom_ids:
                    table_collision = True

        wrench = np.zeros(6, dtype=np.float64)
        if self.force_sensor_id >= 0:
            adr = self.model.sensor_adr[self.force_sensor_id]
            wrench[:3] = self.data.sensordata[adr : adr + 3]
        if self.torque_sensor_id >= 0:
            adr = self.model.sensor_adr[self.torque_sensor_id]
            wrench[3:] = self.data.sensordata[adr : adr + 3]

        return ContactState(
            in_contact=num_peg_contacts > 0,
            num_contacts=num_peg_contacts,
            peg_hole_contact=peg_hole_contact,
            peg_bottom_contact=peg_bottom_contact,
            table_collision=table_collision,
            total_contact_force_n=peg_contact_force,
            peak_contact_force_n=max(self._peak_contact_force, peg_contact_force),
            wrench_ee=wrench,
            is_jammed=self._jam_steps >= self.config.success_criteria.jam_steps_threshold,
        )

    def _inside_bottom_contact(self, position: np.ndarray) -> bool:
        spec = self._holes[self.active_hole]
        bottom = spec["bottom_geom_id"]
        local = self.data.geom_xmat[bottom].reshape(3, 3).T @ (
            position - self.data.geom_xpos[bottom]
        )
        # inside base contact only
        angles = np.arange(8) * (np.pi / 4)
        radial = np.cos(angles) * local[0] + np.sin(angles) * local[1]
        return bool(
            abs(local[2] - self.model.geom_size[bottom, 1]) <= 0.001
            and np.all(radial <= spec["inner_radius"] + 1e-5)
        )

    def _apply_sensor_realism(
        self, joint_pos: np.ndarray, ee_pos: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        sr = self.config.sensor_realism
        q_out = joint_pos.copy()
        p_out = ee_pos.copy()
        if self._noise_step != self._step_index:
            rng = np.random.default_rng(
                np.random.SeedSequence([self.config.seed, self._step_index, 9301])
            )
            self._sensor_noise = (rng.normal(size=q_out.shape), rng.normal(size=p_out.shape))
            self._noise_step = self._step_index

        if sr.joint_pos_noise_std_rad > 0.0:
            q_out += self._sensor_noise[0] * sr.joint_pos_noise_std_rad
        if sr.encoder_quantization_rad is not None and sr.encoder_quantization_rad > 0.0:
            step = sr.encoder_quantization_rad
            q_out = np.round(q_out / step) * step

        if sr.ee_pos_noise_std_m > 0.0:
            p_out += self._sensor_noise[1] * sr.ee_pos_noise_std_m
        if sr.cartesian_round_decimals is not None:
            p_out = np.round(p_out, sr.cartesian_round_decimals)

        return q_out, p_out

    def get_observation(self) -> Observation:
        mujoco.mj_forward(self.model, self.data)

        raw_qpos = self.data.qpos[self.qpos_ids].copy()
        raw_qvel = self.data.qvel[self.dof_ids].copy()
        raw_qtrq = self.data.qfrc_actuator[self.dof_ids].copy()

        raw_ee_pos = self.data.site_xpos[self.peg_tip_site_id].copy()
        ee_xmat = self.data.site_xmat[self.peg_tip_site_id].reshape(3, 3)
        ee_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(ee_quat, ee_xmat.flatten())

        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.peg_tip_site_id)
        ee_v_lin = self._jacp[:, self.dof_ids] @ raw_qvel
        ee_v_ang = self._jacr[:, self.dof_ids] @ raw_qvel

        # hole entry frame with local (+z) as entry axis
        hole_pos = self.data.site_xpos[self.hole_entry_site_id].copy()
        hole_xmat = self.data.site_xmat[self.hole_entry_site_id].reshape(3, 3)
        hole_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(hole_quat, hole_xmat.flatten())

        obs_qpos, obs_ee_pos = self._apply_sensor_realism(raw_qpos, raw_ee_pos)
        rel_hole = hole_xmat.T @ (obs_ee_pos - hole_pos)
        peg_to_hole_local = np.array([rel_hole[0], rel_hole[1], -rel_hole[2]], dtype=np.float64)

        contact = self._read_contact_state()

        return Observation(
            timestamp=float(self.data.time),
            step_index=self._step_index,
            ee_pos=obs_ee_pos,
            ee_quat=ee_quat,
            ee_vel_linear=ee_v_lin,
            ee_vel_angular=ee_v_ang,
            joint_pos=obs_qpos,
            joint_vel=raw_qvel,
            joint_torque=raw_qtrq,
            peg_pos=obs_ee_pos.copy(),
            peg_quat=ee_quat.copy(),
            hole_pos=hole_pos,
            hole_quat=hole_quat,
            peg_to_hole_local=peg_to_hole_local,
            contact=contact,
        )

    def _evaluate_status(self, obs: Observation) -> Tuple[EpisodeStatus, Dict[str, Any]]:
        crit = self.config.success_criteria
        hole_R = self.data.site_xmat[self.hole_entry_site_id].reshape(3, 3)
        relative = hole_R.T @ (
            self.data.site_xpos[self.peg_tip_site_id] - self.data.site_xpos[self.hole_entry_site_id]
        )
        lateral_err = float(np.linalg.norm(relative[:2]))
        insertion_depth = float(-relative[2])

        peg_z = _quat_to_rotmat(obs.peg_quat)[:, 2]
        hole_z = _quat_to_rotmat(obs.hole_quat)[:, 2]
        cos_tilt = float(np.clip(-np.dot(peg_z, hole_z), -1.0, 1.0))
        tilt_err = float(np.arccos(cos_tilt))

        info = {
            "lateral_error_m": lateral_err,
            "insertion_depth_m": insertion_depth,
            "tilt_error_rad": tilt_err,
            "active_hole": self.active_hole,
            "peak_contact_force_n": obs.contact.peak_contact_force_n,
            "peg_bottom_contact": obs.contact.peg_bottom_contact,
        }

        if obs.contact.peak_contact_force_n > crit.max_contact_force_n:

            return EpisodeStatus.FAILURE_COLLISION, info
        if obs.contact.is_jammed:

            return EpisodeStatus.FAILURE_JAMMED, info
        ws_min = np.asarray(self.config.control_limits.workspace_min)
        ws_max = np.asarray(self.config.control_limits.workspace_max)
        actual = self.data.site_xpos[self.peg_tip_site_id]
        if np.any(actual < ws_min - 0.005) or np.any(actual > ws_max + 0.005):

            return EpisodeStatus.FAILURE_OUT_OF_BOUNDS, info

        if obs.contact.peg_bottom_contact:
            return EpisodeStatus.SUCCESS, info

        if crit.max_episode_steps and self._step_index >= crit.max_episode_steps:
            return EpisodeStatus.FAILURE_TIMEOUT, info

        return EpisodeStatus.RUNNING, info

    def hold(self) -> None:
        self._q_target = self.data.qpos[self.qpos_ids].copy()
        self.data.ctrl[self.actuator_ids] = self._q_target
        self._prev_twist[:] = 0
        self._filtered_twist[:] = 0
        self._cmd_queue = deque(np.zeros(6) for _ in self._cmd_queue)

    def close(self) -> None:
        pass
