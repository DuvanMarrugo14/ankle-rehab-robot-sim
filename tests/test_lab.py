import os
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("linux") and not os.environ.get("DISPLAY"), reason="needs a display"
)


@pytest.fixture(scope="module")
def app():
    from qtpy import QtWidgets

    from ankle_robot.lab import apply_theme

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    apply_theme(app)
    return app


@pytest.fixture
def lab(app):
    from ankle_robot.lab import Lab

    window = Lab()
    window.show()
    app.processEvents()
    yield window
    window.close()
    window.deleteLater()
    app.processEvents()


def test_therapy_session_plays_to_the_end(lab, app):
    from ankle_robot.lab import PLAYBACK

    assert lab.session is not None
    lab.playback_box.setCurrentText(list(PLAYBACK)[-1])
    lab.toggle_run()
    for _ in range(200):
        lab._tick()
        if not lab.running:
            break
    assert not lab.running
    assert lab.time == pytest.approx(lab.session.t[-1])
    np.testing.assert_allclose(lab.theta, lab.session.theta[-1])


def test_every_child_and_motion_builds_a_session(lab):
    from ankle_robot.therapy import INFANTS, MOTIONS

    for infant in INFANTS:
        lab.infant_box.setCurrentText(infant)
        for motion in MOTIONS:
            lab.motion_box.setCurrentText(motion)
            assert lab.session is not None, (infant, motion)


def test_ankle_sliders_solve_inverse_kinematics(lab):
    from ankle_robot.lab import MODES
    from ankle_robot.robot import foot_angles

    lab.mode_box.setCurrentText(MODES[1])
    lab.ankle_rows["dorsiflexion"].set_value(20)
    lab.ankle_rows["eversion"].set_value(-8)
    np.testing.assert_allclose(foot_angles(lab.R)[:2], [20, -8], atol=1e-9)
    assert lab.error.text() == ""
    lab.ankle_rows["dorsiflexion"].set_value(60)
    lab.ankle_rows["eversion"].set_value(45)
    assert lab.error.text() != ""
    np.testing.assert_allclose(lab.robot.constraints(lab.theta, lab.R), 0, atol=1e-9)


def test_motor_sliders_solve_forward_kinematics(lab):
    from ankle_robot.lab import MODES

    lab.mode_box.setCurrentText(MODES[2])
    lab.motor_rows[0].set_value(-70)
    np.testing.assert_allclose(np.degrees(lab.theta), [-70, -90, -90], atol=1e-9)
    np.testing.assert_allclose(lab.robot.constraints(lab.theta, lab.R), 0, atol=1e-9)
    for _ in range(5):
        lab._tick()


def test_changing_the_robot_rebuilds_the_workspace(lab):
    before = lab.info["Workspace GCI"].text()
    lab.robot_rows["alpha"].set_value(45)
    assert lab.robot.alpha == pytest.approx(np.radians(45))
    assert lab.info["Workspace GCI"].text() != before
    lab.working_box.setCurrentIndex(7)
    assert lab.mode == (1, 1, 1)
