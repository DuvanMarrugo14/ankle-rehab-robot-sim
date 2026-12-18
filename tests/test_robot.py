import numpy as np
import pytest

from ankle_robot.robot import WORKING_MODES, SphericalRobot, Unreachable, foot_angles, foot_orientation, indices

THESIS_TABLE_4_4 = np.array([
    [0.2413, -0.97, -0.0312, 0.6087, 0.6524, 0.4514, -0.8506, 0.3174, -0.4192],
    [-0.4964, -0.0763, -0.8647, 0.8526, 0.5208, 0.0428, -0.3558, -0.4451, 0.8217],
    [0.4806, 0.1382, 0.866, 0.5119, -0.2519, -0.8213, -0.9926, 0.1126, -0.0445],
    [-0.257, 0.9664, 0.0033, 0.1987, -0.4616, -0.8645, 0.0596, -0.5044, 0.8614],
    [0.257, -0.9664, -0.0033, -0.1987, 0.4616, 0.8645, -0.0596, 0.5044, -0.8614],
    [-0.4806, -0.1382, -0.866, -0.5119, 0.2519, 0.8213, 0.9926, -0.1126, 0.0445],
    [0.4964, 0.0764, 0.8647, -0.8526, -0.5208, -0.0428, 0.3558, 0.4451, -0.8218],
    [-0.2411, 0.97, 0.0315, -0.6094, -0.6523, -0.4507, 0.85, -0.3179, 0.4201],
]).reshape(8, 3, 3)


@pytest.fixture
def robot():
    return SphericalRobot()


def test_home_pose_puts_every_motor_at_minus_90(robot):
    theta = robot.inverse(np.eye(3))
    np.testing.assert_allclose(np.degrees(theta), [-90, -90, -90])
    assert robot.assembly(theta, np.eye(3)) == "l-l-l"


def test_platform_axes_are_120_degrees_apart(robot):
    v = robot.v_home
    assert np.degrees(robot.platform_angle) == pytest.approx(120)
    np.testing.assert_allclose([v[0] @ v[1], v[1] @ v[2], v[0] @ v[2]], -0.5)


def test_forward_kinematics_finds_the_eight_assembly_modes_of_the_thesis(robot):
    # Table 4.4 measures every motor from its own leg frame: theta here = theta there - 2 eta.
    theta = np.radians([75, 90, 65]) - 2 * robot.eta
    found = np.array([robot.v(R) for R in robot.forward_all(theta)])
    assert len(found) == 8
    for expected in THESIS_TABLE_4_4:
        assert np.abs(found - expected).max(axis=(1, 2)).min() < 1e-3


def test_thesis_postures_l_l_l_and_r_r_r(robot):
    theta = np.radians([75, 90, 65]) - 2 * robot.eta
    solutions = robot.forward_all(theta)
    for row, name in ((0, "l-l-l"), (7, "r-r-r")):
        closest = min(solutions, key=lambda R: np.abs(robot.v(R) - THESIS_TABLE_4_4[row]).max())
        assert robot.assembly(theta, closest) == name


@pytest.mark.parametrize("angles", [(0, 0, 0), (25, 10, 0), (-38, -14, 5), (10, 20, -12), (40, -25, 18)])
def test_inverse_then_forward_returns_the_same_orientation(robot, angles):
    R = foot_orientation(*angles)
    theta = robot.inverse(R)
    np.testing.assert_allclose(robot.constraints(theta, R), 0, atol=1e-12)
    R_back = robot.forward(theta, np.eye(3))
    np.testing.assert_allclose(R_back, R, atol=1e-9)
    np.testing.assert_allclose(foot_angles(R_back), angles, atol=1e-6)


def test_every_working_mode_closes_the_legs(robot):
    R = foot_orientation(15, -8, 3)
    solutions = robot.inverse_all(R)
    assert set(solutions) == set(WORKING_MODES)
    for theta in solutions.values():
        np.testing.assert_allclose(robot.constraints(theta, R), 0, atol=1e-12)
    assert len({tuple(np.round(t, 6)) for t in solutions.values()}) == 8


def test_orientation_outside_the_workspace_is_rejected(robot):
    with pytest.raises(Unreachable):
        robot.inverse(foot_orientation(85, 0))


def test_jacobian_matches_finite_differences(robot):
    R = foot_orientation(12, 7, -4)
    theta = robot.inverse(R)
    J = robot.jacobian(theta, R)
    h = 1e-6
    for k in range(3):
        step = np.zeros(3)
        step[k] = h
        R_next = robot.forward(theta + step, R)
        skew = (R_next - R) @ R.T / h
        omega = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        np.testing.assert_allclose(omega, J[:, k], atol=1e-5)


def test_serial_singularity_at_the_edge_of_a_leg_workspace(robot):
    edge = np.arcsin(np.cos(robot.alpha - robot.beta))
    R = np.array([[1, 0, 0], [0, np.cos(edge), -np.sin(edge)], [0, np.sin(edge), np.cos(edge)]])
    theta = robot.inverse(R)
    assert robot.singularity(theta, R)["serial"] < 1e-6


def test_indices_of_home_pose(robot):
    idx = indices(robot.jacobian(robot.inverse(np.eye(3)), np.eye(3)))
    assert 0 < idx["isotropy"] <= 1
    assert idx["condition"] == pytest.approx(1 / idx["isotropy"])
    assert idx["manipulability"] > 0


def test_leg_gap_and_collision_limit(robot):
    assert np.degrees(robot.leg_gap(np.radians([-90, -90, -90]))) == pytest.approx(120)
    assert robot.collides(np.radians([-90, -205, -90]))
