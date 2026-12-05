import numpy as np

from duck_robot.gait import SHOW_MOTIONS, foot_offsets, show_motion
from duck_robot.model import HOME_Q

from .conftest import requires_model


def test_foot_offsets_pattern() -> None:
    cmd = np.array([0.2, 0.0, 0.0])
    off = foot_offsets(0.25, cmd)
    assert off.shape == (2, 4)
    assert off[0, 2] > 0.0 and off[1, 2] == 0.0  # left swings, right in stance
    off = foot_offsets(0.75, cmd)
    assert off[1, 2] > 0.0 and off[0, 2] == 0.0
    # stance foot moves backwards relative to the body when walking forward
    assert foot_offsets(0.6, cmd)[0, 0] > foot_offsets(0.9, cmd)[0, 0]


def test_show_motions_bounded() -> None:
    for name in SHOW_MOTIONS:
        for t in np.linspace(0, 4, 50):
            head, mouth = show_motion(name, float(t))
            assert head.shape == (4,)
            assert np.all(np.abs(head) <= 1.0)
            assert 0.0 <= mouth <= 0.3


@requires_model
def test_reference_shapes_and_symmetry() -> None:
    from duck_robot.env import gait_generator

    g = gait_generator()
    q = g.reference(0.0, np.zeros(3))
    assert q.shape == (10,)
    np.testing.assert_allclose(q, HOME_Q[:10], atol=0.02)
    cmd = np.array([0.15, 0.0, 0.0])
    for p in (0.1, 0.3, 0.45):
        left = g.reference(p, cmd)[:5]
        right_half_later = g.reference(p + 0.5, cmd)[5:]
        np.testing.assert_allclose(left, -right_half_later, atol=1e-3)  # mirrored legs
