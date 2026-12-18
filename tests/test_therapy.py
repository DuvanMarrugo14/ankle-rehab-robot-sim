import numpy as np
import pytest

from ankle_robot.robot import SphericalRobot
from ankle_robot.simulation import global_conditioning_index, simulate, workspace_map
from ankle_robot.therapy import INFANTS, cubic_through, therapy_path


def test_six_children_from_the_thesis():
    assert len(INFANTS) == 6
    assert INFANTS["Infant 1"].plantarflexion == 38.9
    assert INFANTS["Infant 6"].cerebral_palsy


def test_cubic_segments_hit_every_knot_at_rest():
    t = np.array([0, 5, 10, 15])
    y = np.array([0, 27.9, -38.9, 0])
    position, speed, _ = cubic_through(t, y, t)
    np.testing.assert_allclose(position, y)
    np.testing.assert_allclose(speed, 0, atol=1e-12)


def test_therapy_path_reaches_the_measured_range():
    path = therapy_path("Infant 3", cycles=2)
    assert path.t[-1] == pytest.approx(30)
    assert path.angles[:, 0].max() == pytest.approx(28.6, abs=1e-6)
    assert path.angles[:, 0].min() == pytest.approx(-40.1, abs=1e-6)
    assert path.angles[:, 1].max() == pytest.approx(14.9, abs=1e-6)
    np.testing.assert_allclose(path.angles[[0, -1]], 0, atol=1e-9)


def test_single_motion_paths_keep_the_other_angle_still():
    path = therapy_path("Infant 2", motion="Eversion / inversion")
    np.testing.assert_allclose(path.angles[:, 0], 0)
    assert np.ptp(path.angles[:, 1]) > 29


@pytest.mark.parametrize("name", list(INFANTS))
def test_every_child_session_runs_and_matches_forward_kinematics(name):
    session = simulate(SphericalRobot(), therapy_path(name, dt=0.05))
    summary = session.summary()
    assert summary["IK/FK error [rad]"] < 1e-8
    assert summary["smallest leg gap [deg]"] > 15
    assert summary["lowest isotropy"] > 0.1
    np.testing.assert_allclose(session.theta_dot[[0, -1]], 0, atol=1e-2)


def test_motor_power_equals_the_rate_of_change_of_energy():
    session = simulate(SphericalRobot(), therapy_path("Infant 1", dt=0.01))
    power = np.einsum("ij,ij->i", session.torque, session.theta_dot)
    energy_rate = np.gradient(session.energy, session.dt)
    inner = slice(5, -5)
    assert np.abs(power - energy_rate)[inner].max() < 0.01 * np.abs(power).max()


def test_workspace_map_and_gci():
    grid = workspace_map(SphericalRobot(), np.linspace(-80, 80, 17), np.linspace(-60, 60, 13))
    assert grid.shape == (13, 17)
    assert np.isnan(grid).any() and np.isfinite(grid).any()
    assert 0 < global_conditioning_index(grid) <= 1
