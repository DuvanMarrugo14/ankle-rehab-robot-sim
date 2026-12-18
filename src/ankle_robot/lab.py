"""Interactive lab: drive the robot by ankle angles, by motor angles or along a therapy path."""

from __future__ import annotations

import argparse
import sys
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

from ankle_robot.dynamics import MassProperties, bodies, torque_and_energy
from ankle_robot.model import LEG_COLORS, RobotScene
from ankle_robot.robot import HOME_MODE, WORKING_MODES, SphericalRobot, Unreachable, foot_angles, foot_orientation, indices
from ankle_robot.simulation import Session, global_conditioning_index, simulate, workspace_map
from ankle_robot.therapy import INFANTS, MOTIONS, therapy_path

FRAME_MS = 30
PLAYBACK = {"0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}
MODES = ("Therapy path", "Ankle angles (inverse kinematics)", "Motor angles (forward kinematics)")
MAP_DORSI = np.linspace(-80, 80, 81)
MAP_EVERSION = np.linspace(-60, 60, 61)
HISTORY_SECONDS = 20.0
SMOOTHING = 0.3
MAX_JUMP = 25.0
NEAR_SINGULAR = 0.05
TOE = np.array([0.0, 0.125, 0.062])
SESSION_DT = 0.05

STYLE = """
QWidget { background: #1f2124; color: #d8dadd; font-size: 9pt; }
QGroupBox { border: 1px solid #34373c; border-radius: 4px; margin-top: 16px; padding: 8px 6px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #8fb8d8; font-weight: bold; }
QPushButton { background: #33363b; border: 1px solid #44484e; border-radius: 3px; padding: 5px 8px; }
QPushButton:hover { background: #3d4147; }
QPushButton:checked { background: #2f5d80; border-color: #3f7aa6; }
QPushButton:disabled { color: #6b6f75; }
QSlider::groove:horizontal { height: 4px; background: #44484e; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; background: #8fb8d8; border-radius: 6px; }
QScrollArea { border: none; }
QScrollBar:vertical { background: #1f2124; width: 8px; margin: 0; }
QScrollBar::handle:vertical { background: #44484e; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QLabel#hint { color: #9a9ea4; }
QLabel#error { color: #ff7a6b; }
QLabel#value { font-family: Consolas, monospace; color: #f0f0f0; }
"""


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: float
    low: float
    high: float
    step: float
    decimals: int = 1


ANKLE_PARAMS = [
    Param("dorsiflexion", "Dorsiflexion [deg]", 0, -60, 60, 0.5),
    Param("eversion", "Eversion [deg]", 0, -45, 45, 0.5),
    Param("abduction", "Abduction [deg]", 0, -14.5, 22, 0.5),
]
MOTOR_PARAMS = [Param(f"theta{i}", f"Motor {i + 1} [deg]", -90, -180, 180, 0.5) for i in range(3)]
ROBOT_PARAMS = [
    Param("alpha", "Proximal arc alpha [deg]", 60, 30, 90, 1, 0),
    Param("beta", "Distal arc beta [deg]", 90, 45, 120, 1, 0),
    Param("gap", "Min. leg gap [deg]", 15, 0, 60, 1, 0),
]


class ParamRow(QtWidgets.QWidget):
    """A slider and a spin box bound together."""

    changed = QtCore.Signal(str, float)

    def __init__(self, param: Param):
        super().__init__()
        self.param = param
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, int(round((param.high - param.low) / param.step)))
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setRange(param.low, param.high)
        self.spin.setSingleStep(param.step)
        self.spin.setDecimals(param.decimals)
        self.spin.setFixedWidth(64)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider)
        layout.addWidget(self.spin)
        self.slider.valueChanged.connect(lambda k: self.spin.setValue(param.low + k * param.step))
        self.spin.valueChanged.connect(self._spin_changed)
        self.set_value(param.default)

    def _spin_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round((value - self.param.low) / self.param.step)))
        self.slider.blockSignals(False)
        self.changed.emit(self.param.name, value)

    def set_value(self, value: float, quiet: bool = False) -> None:
        self.spin.blockSignals(quiet)
        self.spin.setValue(float(np.clip(value, self.param.low, self.param.high)))
        self.spin.blockSignals(False)
        if quiet:
            self.slider.blockSignals(True)
            self.slider.setValue(int(round((self.spin.value() - self.param.low) / self.param.step)))
            self.slider.blockSignals(False)

    def value(self) -> float:
        return self.spin.value()


class Lab(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ankle rehabilitation robot lab")
        area = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, int(area.width() * 0.95)), min(1000, int(area.height() * 0.95)))
        self.robot = SphericalRobot()
        self.mode = HOME_MODE
        self.R = np.eye(3)
        self.theta = self.robot.inverse(self.R, self.mode)
        self.session: Session | None = None
        self.time = 0.0
        self.running = False
        self.clock = 0.0
        self.history: deque = deque()
        self._isotropy = 1.0
        self._omegas = None
        self._speed = np.zeros(3)
        self._alphas = np.zeros((7, 3))
        self.mass = MassProperties()

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#e9eef3", top="#7c98b6")
        self.plotter.enable_anti_aliasing("ssaa")
        self.scene = RobotScene(self.plotter, self.robot)

        panel = self._build_panel()
        plots = self._build_plots()
        center = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        center.addWidget(self.plotter.interactor)
        center.addWidget(plots)
        center.setStretchFactor(0, 3)
        center.setStretchFactor(1, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(330)
        root = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(root)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(scroll)
        layout.addWidget(center, 1)
        self.setCentralWidget(root)

        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.toggle_run)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+R"), self, activated=self.reset)
        self.timer = QtCore.QTimer(self, interval=FRAME_MS, timeout=self._tick)
        self.timer.start()
        self.refresh_map()
        self.set_mode(MODES[0])

    def _build_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)

        box, form = _group("Mode")
        self.mode_box = QtWidgets.QComboBox()
        self.mode_box.addItems(MODES)
        self.mode_box.currentTextChanged.connect(self.set_mode)
        self.mode_hint = _label("", "hint")
        form.addRow(self.mode_box)
        form.addRow(self.mode_hint)
        layout.addWidget(box)

        self.therapy_group, form = _group("Therapy path")
        self.infant_box = QtWidgets.QComboBox()
        self.infant_box.addItems(list(INFANTS))
        self.motion_box = QtWidgets.QComboBox()
        self.motion_box.addItems(MOTIONS)
        self.period_box = QtWidgets.QDoubleSpinBox()
        self.period_box.setRange(3, 60)
        self.period_box.setValue(15)
        self.period_box.setSuffix(" s")
        self.cycles_box = QtWidgets.QSpinBox()
        self.cycles_box.setRange(1, 10)
        self.infant_info = _label("", "hint")
        for widget in (self.infant_box, self.motion_box):
            widget.currentTextChanged.connect(lambda _: self.rebuild_session())
        self.period_box.valueChanged.connect(lambda _: self.rebuild_session())
        self.cycles_box.valueChanged.connect(lambda _: self.rebuild_session())
        form.addRow("Child", self.infant_box)
        form.addRow("Motion", self.motion_box)
        form.addRow("Period", self.period_box)
        form.addRow("Cycles", self.cycles_box)
        form.addRow(self.infant_info)
        layout.addWidget(self.therapy_group)

        self.ankle_group, form = _group("Ankle angles")
        self.ankle_rows = {}
        for param in ANKLE_PARAMS:
            row = ParamRow(param)
            row.changed.connect(lambda *_: self._ankle_changed())
            self.ankle_rows[param.name] = row
            form.addRow(param.label, row)
        layout.addWidget(self.ankle_group)

        self.motor_group, form = _group("Motor angles")
        self.motor_rows = []
        for param in MOTOR_PARAMS:
            row = ParamRow(param)
            row.changed.connect(lambda *_: self._motors_changed())
            self.motor_rows.append(row)
            form.addRow(param.label, row)
        layout.addWidget(self.motor_group)

        self.error = _label("", "error")
        layout.addWidget(self.error)

        box, form = _group("Robot")
        self.robot_rows = {}
        for param in ROBOT_PARAMS:
            row = ParamRow(param)
            row.changed.connect(lambda *_: self._robot_changed())
            self.robot_rows[param.name] = row
            form.addRow(param.label, row)
        self.working_box = QtWidgets.QComboBox()
        self.working_box.addItems([_mode_name(m) for m in WORKING_MODES])
        self.working_box.setCurrentText(_mode_name(HOME_MODE))
        self.working_box.currentIndexChanged.connect(lambda _: self._robot_changed())
        form.addRow("Working mode", self.working_box)
        layout.addWidget(box)

        box, form = _group("Simulation")
        self.play_button = QtWidgets.QPushButton("Play", checkable=True, clicked=self.toggle_run)
        step = QtWidgets.QPushButton("Step", clicked=self.step_once)
        reset = QtWidgets.QPushButton("Reset", clicked=self.reset)
        self.sim_buttons = _row(self.play_button, step, reset)
        self.playback_box = QtWidgets.QComboBox()
        self.playback_box.addItems(list(PLAYBACK))
        self.playback_box.setCurrentText("1x")
        form.addRow(self.sim_buttons)
        form.addRow("Playback", self.playback_box)
        layout.addWidget(box)

        box, form = _group("View")
        views = _row(*[QtWidgets.QPushButton(name, clicked=lambda _, n=name: self._set_view(n)) for name in ("Iso", "Front", "Side", "Top")])
        self.axes_check = QtWidgets.QCheckBox("Joint axes u, w, v")
        self.axes_check.toggled.connect(self._toggle_axes)
        self.foot_check = QtWidgets.QCheckBox("Foot")
        self.foot_check.setChecked(True)
        self.foot_check.toggled.connect(lambda on: (self.scene.set_foot_visible(on), self.plotter.render()))
        self.trail_check = QtWidgets.QCheckBox("Trace of the toes")
        self.trail_check.toggled.connect(lambda _: self._update_trail())
        form.addRow(views)
        form.addRow(self.axes_check)
        form.addRow(self.foot_check)
        form.addRow(self.trail_check)
        layout.addWidget(box)

        box, form = _group("Info")
        self.info = {}
        for key in ("Time", "Motors", "Ankle", "Assembly", "Isotropy", "Manipulability", "Leg gap", "Torque", "Workspace GCI"):
            self.info[key] = _label("–", "value")
            form.addRow(key, self.info[key])
        layout.addWidget(box)
        layout.addStretch(1)
        return panel

    def _build_plots(self) -> QtWidgets.QWidget:
        pg.setConfigOptions(antialias=True, background="#1f2124", foreground="#d8dadd")
        widget = pg.GraphicsLayoutWidget()
        self.curves: dict[str, list] = {}
        self.cursors = []
        specs = [
            ("angle", "Motor angle [deg]", 3, 2.0),
            ("speed", "Motor speed [rad/s]", 3, 0.1),
            ("torque", "Motor torque [N m]", 3, 0.1),
            ("isotropy", "Isotropy 1/cond(J)", 1, 0.1),
        ]
        for key, title, count, min_range in specs:
            plot = widget.addPlot(title=title)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setLabel("bottom", "t [s]")
            plot.setLimits(minYRange=min_range)
            colors = LEG_COLORS if count == 3 else ["#e9c46a"]
            self.curves[key] = [plot.plot(pen=pg.mkPen(c, width=2)) for c in colors]
            cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ffffff", width=1, style=QtCore.Qt.DashLine))
            plot.addItem(cursor)
            self.cursors.append(cursor)
        map_plot = widget.addPlot(title="Workspace: isotropy over ankle angles")
        map_plot.setLabel("bottom", "dorsiflexion [deg]")
        map_plot.setLabel("left", "eversion [deg]")
        self.map_image = pg.ImageItem()
        self.map_image.setColorMap(pg.colormap.get("viridis"))
        map_plot.addItem(self.map_image)
        self.map_path = map_plot.plot(pen=pg.mkPen("#ffffff", width=2))
        self.map_marker = pg.ScatterPlotItem(size=11, brush=pg.mkBrush("#e63946"), pen=pg.mkPen("#ffffff"))
        map_plot.addItem(self.map_marker)
        map_plot.setXRange(MAP_DORSI[0], MAP_DORSI[-1], padding=0)
        map_plot.setYRange(MAP_EVERSION[0], MAP_EVERSION[-1], padding=0)
        map_plot.disableAutoRange()
        widget.setMinimumHeight(220)
        return widget

    def set_mode(self, name: str) -> None:
        self.pause()
        self.error.setText("")
        therapy, ankle, motors = (name == m for m in MODES)
        self.therapy_group.setVisible(therapy)
        self.ankle_group.setVisible(ankle)
        self.motor_group.setVisible(motors)
        self.sim_buttons.setEnabled(therapy)
        self.mode_hint.setText({
            MODES[0]: "Play a therapy session built from the ankle range of one of the six children.",
            MODES[1]: "Move the ankle sliders. The robot solves the inverse kinematics for every change.",
            MODES[2]: "Move the motor sliders. The robot solves the forward kinematics from its current assembly.",
        }[name])
        self.history.clear()
        if therapy:
            self.rebuild_session()
        else:
            self.map_path.setData([], [])
            for row, value in zip(self.ankle_rows.values(), foot_angles(self.R)):
                row.set_value(value, quiet=True)
            for row, value in zip(self.motor_rows, np.degrees(self.theta)):
                row.set_value(value, quiet=True)
            self._show_pose()

    def _current_mode(self) -> str:
        return self.mode_box.currentText()

    def rebuild_session(self) -> None:
        if self._current_mode() != MODES[0]:
            return
        infant = INFANTS[self.infant_box.currentText()]
        self.infant_info.setText(
            f"{infant.age} years, {'with' if infant.cerebral_palsy else 'without'} cerebral palsy. "
            f"Dorsiflexion {infant.dorsiflexion}°, plantarflexion {infant.plantarflexion}°, "
            f"eversion {infant.eversion}°, inversion {infant.inversion}°."
        )
        path = therapy_path(infant, self.motion_box.currentText(), self.period_box.value(), self.cycles_box.value(),
                            abduction=self.ankle_rows["abduction"].value(), dt=SESSION_DT)
        try:
            self.session = simulate(self.robot, path, self.mode)
        except Unreachable as exc:
            self.session = None
            self.error.setText(f"The robot cannot follow this path: {exc}.")
            for curves in self.curves.values():
                for curve in curves:
                    curve.setData([], [])
            self.map_path.setData([], [])
            return
        self.error.setText("")
        s = self.session
        for k in range(3):
            self.curves["angle"][k].setData(s.t, np.degrees(s.theta[:, k]))
            self.curves["speed"][k].setData(s.t, s.theta_dot[:, k])
            self.curves["torque"][k].setData(s.t, s.torque[:, k])
        self.curves["isotropy"][0].setData(s.t, s.isotropy)
        self.map_path.setData(s.foot[:, 0], s.foot[:, 1])
        self.time = 0.0
        self._show_session_frame()

    def _ankle_changed(self) -> None:
        if self._current_mode() == MODES[0]:
            self.rebuild_session()
            return
        if self._current_mode() != MODES[1]:
            return
        R = foot_orientation(*(row.value() for row in self.ankle_rows.values()))
        try:
            theta = self.robot.inverse(R, self.mode)
        except Unreachable as exc:
            self.error.setText(f"Out of reach: {exc}.")
            return
        if self.robot.collides(theta):
            self.error.setText(f"Two proximal links would come closer than {np.degrees(self.robot.min_leg_gap):.0f}°.")
            return
        self.error.setText("")
        self.theta = theta + 2 * np.pi * np.round((self.theta - theta) / (2 * np.pi))
        self.R = R
        self._show_pose()

    def _motors_changed(self) -> None:
        if self._current_mode() != MODES[2]:
            return
        theta = np.radians([row.value() for row in self.motor_rows])
        try:
            R = self.robot.forward(theta, self.R)
        except Unreachable:
            self.error.setText("The legs cannot close for these motor angles.")
            return
        jump = np.degrees(np.arccos(np.clip((np.trace(R @ self.R.T) - 1) / 2, -1, 1)))
        if jump > MAX_JUMP:
            self.error.setText("The platform would flip to another assembly mode: there is a singularity in between.")
            return
        if self.robot.collides(theta):
            self.error.setText(f"Two proximal links would come closer than {np.degrees(self.robot.min_leg_gap):.0f}°.")
            return
        self.error.setText("")
        self.theta, self.R = theta, R
        self._show_pose()

    def _robot_changed(self) -> None:
        alpha, beta, gap = (np.radians(self.robot_rows[k].value()) for k in ("alpha", "beta", "gap"))
        self.robot = replace(self.robot, alpha=alpha, beta=beta, min_leg_gap=gap)
        self.mode = WORKING_MODES[self.working_box.currentIndex()]
        self.scene.set_robot(self.robot)
        self.R = np.eye(3)
        try:
            self.theta = self.robot.inverse(self.R, self.mode)
        except Unreachable:
            self.error.setText("This robot cannot reach its home pose. Try a longer distal arc.")
        self.refresh_map()
        self.set_mode(self._current_mode())

    def refresh_map(self) -> None:
        values = workspace_map(self.robot, MAP_DORSI, MAP_EVERSION, mode=self.mode)
        self.info["Workspace GCI"].setText(f"{global_conditioning_index(values):.3f}")
        top = np.nanmax(values) if np.isfinite(values).any() else 1.0
        self.map_image.setImage(np.nan_to_num(values, nan=0.0).T, levels=(0, max(0.05, top)))
        self.map_image.setRect(QtCore.QRectF(MAP_DORSI[0], MAP_EVERSION[0], np.ptp(MAP_DORSI), np.ptp(MAP_EVERSION)))

    def reset(self) -> None:
        self.pause()
        self.time = 0.0
        if self._current_mode() == MODES[0]:
            self._show_session_frame()

    def pause(self) -> None:
        self.running = False
        self.play_button.setChecked(False)
        self.play_button.setText("Play")

    def toggle_run(self) -> None:
        if self._current_mode() != MODES[0] or self.session is None:
            self.pause()
            return
        self.running = not self.running
        if self.running and self.time >= self.session.t[-1]:
            self.time = 0.0
        self.play_button.setChecked(self.running)
        self.play_button.setText("Pause" if self.running else "Play")

    def step_once(self) -> None:
        if self.session is None:
            return
        self.pause()
        self.time = min(self.time + 0.25, float(self.session.t[-1]))
        self._show_session_frame()

    def _tick(self) -> None:
        dt = FRAME_MS / 1000
        self.clock += dt
        if self.running and self.session is not None:
            self.time += dt * PLAYBACK[self.playback_box.currentText()]
            if self.time >= self.session.t[-1]:
                self.time = float(self.session.t[-1])
                self.pause()
            self._show_session_frame()
        elif self._current_mode() != MODES[0]:
            self._record_history()

    def _show_session_frame(self) -> None:
        s = self.session
        if s is None:
            return
        k = int(np.clip(round(self.time / s.dt), 0, len(s.t) - 1))
        self.theta, self.R = s.theta[k], s.rotations[k]
        for cursor in self.cursors:
            cursor.setPos(s.t[k])
        self.info["Time"].setText(f"{s.t[k]:5.2f} / {s.t[-1]:.1f} s")
        self.info["Torque"].setText(_triple(s.torque[k], "{:+.2f}") + " N m")
        self._show_pose(update_torque=False)

    def _record_history(self) -> None:
        dt = FRAME_MS / 1000
        raw = (self.theta - self.history[-1][1]) / dt if self.history else np.zeros(3)
        self._speed += dt / (SMOOTHING + dt) * (raw - self._speed)
        speed = self._speed.copy()
        body = bodies(self.robot, self.theta, self.R, self.mass)
        omegas = np.array([Jb @ speed for Jb in body.jacobians])
        raw_alphas = np.zeros_like(omegas) if self._omegas is None else (omegas - self._omegas) / dt
        self._omegas = omegas
        self._alphas += dt / (SMOOTHING + dt) * (raw_alphas - self._alphas)
        alphas = self._alphas
        torque, _ = torque_and_energy(body, omegas, alphas)
        self.history.append((self.clock, self.theta.copy(), self.R, speed, torque, self._isotropy))
        while self.history and self.history[0][0] < self.clock - HISTORY_SECONDS:
            self.history.popleft()
        if len(self.history) < 3:
            return
        t = np.array([h[0] for h in self.history]) - self.clock
        theta = np.unwrap(np.array([h[1] for h in self.history]), axis=0)
        speed = np.array([h[3] for h in self.history])
        torque = np.array([h[4] for h in self.history])
        for k in range(3):
            self.curves["angle"][k].setData(t, np.degrees(theta[:, k]))
            self.curves["speed"][k].setData(t, speed[:, k])
            self.curves["torque"][k].setData(t, torque[:, k])
        self.curves["isotropy"][0].setData(t, [h[5] for h in self.history])
        self.info["Torque"].setText(_triple(torque[-1], "{:+.2f}") + " N m")
        for cursor in self.cursors:
            cursor.setPos(0)

    def _show_pose(self, update_torque: bool = True) -> None:
        self.scene.update(self.theta, self.R)
        ankle = foot_angles(self.R)
        J = self.robot.jacobian(self.theta, self.R)
        idx = indices(J)
        self._isotropy = idx["isotropy"]
        near = idx["isotropy"] < NEAR_SINGULAR
        if near or self.error.text().startswith("Close to"):
            self.error.setText(f"Close to a singularity (isotropy {idx['isotropy']:.3f})." if near else "")
        self.info["Motors"].setText(_triple(np.degrees(self.theta), "{:+.1f}") + " °")
        self.info["Ankle"].setText(_triple(ankle, "{:+.1f}") + " °")
        self.info["Assembly"].setText(self.robot.assembly(self.theta, self.R))
        self.info["Isotropy"].setText(f"{idx['isotropy']:.3f}")
        self.info["Manipulability"].setText(f"{idx['manipulability']:.3f}")
        self.info["Leg gap"].setText(f"{np.degrees(self.robot.leg_gap(self.theta)):.1f} °")
        if update_torque:
            self.info["Time"].setText("–")
        self.map_marker.setData([ankle[0]], [ankle[1]])
        self._update_trail()
        self.plotter.render()

    def _update_trail(self) -> None:
        if not self.trail_check.isChecked():
            self.scene.set_trail(np.empty((0, 3)))
        elif self._current_mode() == MODES[0] and self.session is not None:
            toes = self.session.rotations @ TOE
            k = int(np.clip(round(self.time / self.session.dt), 1, len(self.session.t)))
            self.scene.set_trail(toes[:k])
        else:
            toes = np.array([h[2] @ TOE for h in self.history])
            self.scene.set_trail(toes)

    def _toggle_axes(self, on: bool) -> None:
        self.scene.set_axes_visible(on)
        self.scene.update(self.theta, self.R)
        self.plotter.render()

    def _set_view(self, name: str) -> None:
        getattr(self.scene, f"view_{name.lower()}")()
        self.plotter.render()

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.plotter.close()
        super().closeEvent(event)


def apply_theme(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    for role, color in [
        (QtGui.QPalette.Window, "#1f2124"),
        (QtGui.QPalette.WindowText, "#d8dadd"),
        (QtGui.QPalette.Base, "#2a2c30"),
        (QtGui.QPalette.AlternateBase, "#26282b"),
        (QtGui.QPalette.Text, "#e4e6e8"),
        (QtGui.QPalette.Button, "#33363b"),
        (QtGui.QPalette.ButtonText, "#d8dadd"),
        (QtGui.QPalette.Highlight, "#2f5d80"),
        (QtGui.QPalette.HighlightedText, "#ffffff"),
        (QtGui.QPalette.ToolTipBase, "#2a2c30"),
        (QtGui.QPalette.ToolTipText, "#e4e6e8"),
    ]:
        palette.setColor(role, QtGui.QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def _mode_name(mode) -> str:
    return " ".join("−" if s < 0 else "+" for s in mode)


def _triple(values, fmt: str) -> str:
    return "  ".join(fmt.format(v) for v in values)


def _group(title: str) -> tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]:
    box = QtWidgets.QGroupBox(title)
    form = QtWidgets.QFormLayout(box)
    form.setLabelAlignment(QtCore.Qt.AlignLeft)
    return box, form


def _label(text: str, kind: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setObjectName(kind)
    label.setWordWrap(True)
    return label


def _row(*widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
    row = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ankle-lab", description="Interactive lab for the ankle rehabilitation robot.")
    parser.add_argument("--mode", choices=["therapy", "ankle", "motors"], default="therapy", help="Mode to open first.")
    args = parser.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    apply_theme(app)
    lab = Lab()
    lab.mode_box.setCurrentIndex(["therapy", "ankle", "motors"].index(args.mode))
    lab.showMaximized()
    app.exec()


if __name__ == "__main__":
    main()
