import mujoco
import numpy as np

from duck_robot.model import (
    HOME_Q,
    JOINT_NAMES,
    joint_addresses,
    load_model,
    set_rough_terrain,
    set_step,
)

from .conftest import requires_model


@requires_model
def test_model_loads_with_motors() -> None:
    m = load_model("flat")
    assert m.nu == len(JOINT_NAMES) == 15
    assert 0.7 < m.body_mass.sum() < 0.95  # ~800 g robot
    # position actuators were converted to plain torque motors
    assert np.all(m.actuator_biasprm[:, :3] == 0)
    qadr, vadr, aid = joint_addresses(m)
    assert len(set(qadr)) == len(JOINT_NAMES)
    assert [m.actuator(i).name for i in aid] == JOINT_NAMES


@requires_model
def test_rough_scene_and_step() -> None:
    m = load_model("rough")
    rng = np.random.default_rng(0)
    set_rough_terrain(m, rng, 0.02)
    hid = m.hfield("terrain").id
    heights = m.hfield_data * m.hfield_size[hid][2]
    assert 0.019 < heights.max() <= 0.0201
    assert heights.min() >= 0.0
    set_step(m, 0.015, 0.3)
    gid = m.geom("step").id
    assert abs(m.geom_pos[gid][2] + m.geom_size[gid][2] - 0.015) < 1e-9


@requires_model
def test_home_pose_feet_on_ground() -> None:
    m = load_model("flat")
    d = mujoco.MjData(m)
    qadr, _, _ = joint_addresses(m)
    d.qpos[3] = 1.0
    d.qpos[2] = 0.12
    d.qpos[qadr] = HOME_Q
    mujoco.mj_forward(m, d)
    zl, zr = d.site("left_foot").xpos[2], d.site("right_foot").xpos[2]
    assert abs(zl - zr) < 1e-6
    assert -0.01 < zl < 0.02
