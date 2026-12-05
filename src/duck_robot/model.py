"""Load Pollen Robotics' Microduck MJCF and wrap it in our scenes (flat / rough / step).

The robot description is NOT vendored in this repository: run ``scripts/fetch_model.sh`` to clone
the pinned commit of https://github.com/pollen-robotics/microduck_rl into ``third_party/``
(MJCF under Apache-2.0, STL meshes under CC BY-NC-SA 4.0, see the README). The location can be
overridden with the ``MICRODUCK_DIR`` environment variable.

We keep the robot exactly as exported but swap its MuJoCo ``position`` actuators for plain torque
motors, because the servo behaviour is simulated in Python by :mod:`duck_robot.actuator`.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOT_SUBDIR = Path("src/mjlab_microduck/robot/microduck")
ROBOT_XML = "robot_groundcontact.xml"  # feet + trunk/head shells collide with the ground

LEG_JOINTS = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]
HEAD_JOINTS = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
ANIM_JOINTS = ["mouth"]
# Our ordering: legs, head (both policy-controlled), then the animation-only mouth.
JOINT_NAMES = LEG_JOINTS + HEAD_JOINTS + ANIM_JOINTS
N_LEG = len(LEG_JOINTS)
N_HEAD = len(HEAD_JOINTS)
N_POLICY = N_LEG + N_HEAD

# Standing pose from microduck_rl's HOME_FRAME (robot/microduck_constants.py, "STAND2").
HOME = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": -0.0873,
    "left_hip_pitch": -0.4579,
    "left_knee": -0.0049,
    "left_ankle": 0.4530,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0873,
    "right_hip_pitch": 0.4579,
    "right_knee": 0.0049,
    "right_ankle": -0.4530,
    "neck_pitch": 0.3491,
    "head_pitch": 0.3491,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "mouth": 0.0,
}
HOME_Q = np.array([HOME[n] for n in JOINT_NAMES])
TRUNK = "trunk_base"
FEET_SITES = ("left_foot", "right_foot")
TERRAINS = ("flat", "rough", "step")
TIMESTEP = 0.004  # s; 5 physics steps per 50 Hz control step


def microduck_dir() -> Path:
    return Path(os.environ.get("MICRODUCK_DIR", REPO_ROOT / "third_party" / "microduck_rl"))


def robot_xml_path() -> Path:
    return microduck_dir() / ROBOT_SUBDIR / ROBOT_XML


def model_available() -> bool:
    return robot_xml_path().is_file()


def _require_model() -> Path:
    path = robot_xml_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Microduck MJCF not found at {path}. Run scripts/fetch_model.sh first "
            "(or set MICRODUCK_DIR)."
        )
    return path


def build_spec(terrain: str = "flat") -> mujoco.MjSpec:
    if terrain not in TERRAINS:
        raise ValueError(f"unknown terrain {terrain!r}, expected one of {TERRAINS}")
    spec = mujoco.MjSpec.from_file(str(_require_model()))
    spec.modelname = f"microduck_{terrain}"
    spec.option.timestep = TIMESTEP
    # servo behaviour is computed in Python -> plain torque motors
    for act in spec.actuators:
        lim = float(act.forcerange[1]) if act.forcerange[1] > 0 else 1.0
        act.set_to_motor()
        act.ctrlrange = [-lim, lim]
        act.ctrllimited = 1
    for geom in spec.geoms:
        if geom.name in ("left_foot_collision", "right_foot_collision"):
            geom.condim = 3
            geom.priority = 1
            geom.friction = [1.0, 0.005, 0.0001]
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 540
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.72, 0.83, 0.95],
        rgb2=[0.97, 0.97, 0.99],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.85, 0.87, 0.83],
        rgb2=[0.76, 0.78, 0.74],
        width=512,
        height=512,
    )
    mat = spec.add_material(name="ground", texrepeat=[20, 20], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.add_material(name="stepmat", rgba=[0.55, 0.6, 0.68, 1])
    wb = spec.worldbody
    wb.add_light(
        pos=[0, 0, 3],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.5, 0.5, 0.5],
    )
    if terrain == "flat":
        wb.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0, 0, 0.05],
            material="ground",
            contype=1,
            conaffinity=1,
        )
    else:
        spec.add_hfield(
            name="terrain",
            nrow=201,
            ncol=201,
            size=[2.0, 2.0, 0.03, 0.02],
            userdata=[0.0] * 201 * 201,
        )
        wb.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname="terrain",
            material="ground",
            contype=1,
            conaffinity=1,
        )
        wb.add_geom(
            name="step",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.3, 0.6, 0.005],
            pos=[0, 0, -1],
            material="stepmat",
            contype=1,
            conaffinity=1,
        )
    return spec


def load_model(terrain: str = "flat") -> mujoco.MjModel:
    """Compile the Microduck in a flat scene, or in the heightfield scene ('rough' / 'step')."""
    return build_spec(terrain).compile()


def joint_addresses(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """qpos addresses, dof addresses and actuator ids of JOINT_NAMES (in that order)."""
    qadr = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES])
    vadr = np.array([model.joint(n).dofadr[0] for n in JOINT_NAMES])
    aid = np.array([model.actuator(n).id for n in JOINT_NAMES])
    return qadr, vadr, aid


def set_rough_terrain(
    model: mujoco.MjModel, rng: np.random.Generator, max_height: float, flat_radius: float = 0.15
) -> None:
    """Fill the heightfield with smooth random bumps of peak-to-peak height ``max_height`` [m].

    A flat patch of radius ``flat_radius`` around the origin keeps spawning well defined.
    """
    hid = model.hfield("terrain").id
    nrow, ncol = int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
    size_x, size_y, size_z, _ = model.hfield_size[hid]
    if max_height <= 0:
        model.hfield_data[:] = 0.0
        return
    cell = 10  # coarse grid of 0.2 m bumps, bilinearly upsampled, plus fine 2 cm noise
    coarse = rng.uniform(0.0, 1.0, size=(nrow // cell + 2, ncol // cell + 2))
    yi = np.linspace(0, coarse.shape[0] - 2.001, nrow)
    xi = np.linspace(0, coarse.shape[1] - 2.001, ncol)
    y0, x0 = np.floor(yi).astype(int), np.floor(xi).astype(int)
    fy, fx = (yi - y0)[:, None], (xi - x0)[None, :]
    smooth = (1 - fy) * ((1 - fx) * coarse[y0][:, x0] + fx * coarse[y0][:, x0 + 1]) + fy * (
        (1 - fx) * coarse[y0 + 1][:, x0] + fx * coarse[y0 + 1][:, x0 + 1]
    )
    fine = rng.uniform(0.0, 1.0, size=(nrow, ncol))
    h = 0.75 * smooth + 0.25 * fine
    h = (h - h.min()) / max(h.max() - h.min(), 1e-9)
    ys = np.linspace(-size_y, size_y, nrow)[:, None]
    xs = np.linspace(-size_x, size_x, ncol)[None, :]
    ramp = np.clip((np.sqrt(xs**2 + ys**2) - flat_radius) / 0.1, 0.0, 1.0)
    model.hfield_data[:] = (h * ramp * max_height / size_z).ravel().astype(np.float32)


def set_step(model: mujoco.MjModel, height: float, distance: float) -> None:
    """Place a box step of ``height`` m whose near edge is ``distance`` m ahead (+x)."""
    gid = model.geom("step").id
    half_len = model.geom_size[gid][0]
    if height <= 0:
        model.geom_pos[gid] = [0.0, 0.0, -1.0]
        return
    model.geom_size[gid][2] = height / 2
    model.geom_pos[gid] = [distance + half_len, 0.0, height / 2]
