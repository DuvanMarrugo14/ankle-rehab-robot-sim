"""3D model of the prototype drawn with PyVista: geared coaxial drive, bent links, platform and shoe."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from ankle_robot.robot import SphericalRobot

LEG_RADII = (0.115, 0.135, 0.155)
LEG_COLORS = ("#d9822b", "#3a86c8", "#5aa469")
LINK_WIDTH = 0.026
LINK_THICKNESS = 0.009
PLATFORM_RADIUS = 0.19
PLATFORM_Z = (0.022, 0.030)
BASE_TOP = -0.19
BASE_BOTTOM = -0.33
FLOOR = -0.43
GEAR_Z = (-0.275, -0.250, -0.225)
SHAFT_RADII = (0.007, 0.011, 0.015)
PINION_DISTANCE = 0.052
AXIS_COLORS = {"u": "#d1495b", "w": "#7b2cbf", "v": "#1d70b8"}

METAL = dict(ambient=0.25, diffuse=0.8, specular=0.6, specular_power=28)
MATTE = dict(ambient=0.25, diffuse=0.85, specular=0.1, specular_power=8)
ALUMINIUM = dict(color="#b7bdc4", **METAL)
DARK_METAL = dict(color="#7a8089", **METAL)
STEEL = dict(color="#dde1e5", **METAL)
BRASS = dict(color="#d2a63c", **METAL)
BLACK = dict(color="#2a2c30", **MATTE)
RED = dict(color="#c0302a", **METAL)
RUBBER = dict(color="#34383d", **MATTE)
SHOE = dict(color="#4a6fa5", **MATTE)
SOLE = dict(color="#ece8df", **MATTE)


def bent_bar(radius: float, angle: float, width: float = LINK_WIDTH, thickness: float = LINK_THICKNESS, segments: int = 3) -> pv.PolyData:
    """Flat bar bent in straight segments around the origin, from +x towards +y by `angle` radians."""
    s = np.linspace(0, angle, segments + 1)
    corner = radius / np.cos(angle / segments / 2)
    r = np.where((s == 0) | (s == angle), radius, corner)
    inner, outer = r - thickness / 2, r + thickness / 2
    rr = np.stack([inner, outer], axis=1)
    S = np.repeat(s[:, None, None], 2, axis=1).repeat(2, axis=2)
    R = np.repeat(rr[:, :, None], 2, axis=2)
    Z = np.broadcast_to(np.array([-width / 2, width / 2]), S.shape)
    grid = pv.StructuredGrid(R * np.cos(S), R * np.sin(S), np.ascontiguousarray(Z))
    return grid.extract_surface(algorithm=None).triangulate()


def _local_box(lengths, center, R: np.ndarray) -> pv.PolyData:
    box = pv.Box(bounds=(-lengths[0] / 2, lengths[0] / 2, -lengths[1] / 2, lengths[1] / 2, -lengths[2] / 2, lengths[2] / 2))
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = center
    return box.transform(M, inplace=False).triangulate()


def joint_block(radius: float, angle: float, size=(0.026, 0.03, 0.034)) -> pv.PolyData:
    """Block on the joint axis at `angle`, sides along radial, tangent and bar width."""
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    tangent = np.array([-np.sin(angle), np.cos(angle), 0.0])
    R = np.stack([radial, tangent, [0, 0, 1]], axis=1)
    return _local_box(size, radial * radius, R)


def pin_caps(radius: float, angle: float, length: float = 0.04, cap: float = 0.0085) -> pv.PolyData:
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    caps = None
    for side in (-1, 1):
        c = pv.Cylinder(center=radial * (radius + side * length / 2), direction=radial, height=0.006, radius=cap, resolution=28)
        caps = c if caps is None else caps.merge(c)
    return caps.triangulate()


def frame_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation whose x axis is a and whose xy plane contains b."""
    e1 = a / np.linalg.norm(a)
    e2 = b - (b @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=1)


def link_meshes(radius: float, angle: float, hub: bool) -> tuple[pv.PolyData, pv.PolyData]:
    """Link body and pin caps in the link frame: from +x by `angle` around the origin."""
    body = bent_bar(radius, angle)
    body = body.merge(joint_block(radius, angle, size=(0.03, 0.034, 0.04)))
    if hub:
        collar = pv.Cylinder(center=(radius, 0, 0), direction=(1, 0, 0), height=0.016, radius=0.03, resolution=48)
        body = body.merge(collar.triangulate())
        caps = pin_caps(radius, angle)
    else:
        body = body.merge(joint_block(radius, 0.0, size=(0.022, 0.03, 0.03)))
        caps = pin_caps(radius, angle).merge(pin_caps(radius, 0.0))
    return body, caps


def platform_mesh(robot: SphericalRobot) -> pv.PolyData:
    """Truncated triangular plate on three brackets, in the platform frame (normal +z)."""
    v = robot.v_home
    outline = []
    for i in range(3):
        a = np.arctan2(v[i, 1], v[i, 0])
        for d in (-0.17, 0.17):
            outline.append(PLATFORM_RADIUS * np.array([np.cos(a + d), np.sin(a + d)]))
    outline = np.array(outline)
    outline = outline[np.argsort(np.arctan2(outline[:, 1], outline[:, 0]))]
    plate = _prism(outline, *PLATFORM_Z)
    for i, radius in enumerate(LEG_RADII):
        a = np.arctan2(v[i, 1], v[i, 0])
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        plate = plate.merge(_local_box((0.034, 0.03, 0.014), R @ np.array([radius, 0, PLATFORM_Z[0] - 0.007]), R))
    return plate


def _prism(outline: np.ndarray, z0: float, z1: float) -> pv.PolyData:
    n = len(outline)
    points = np.vstack([np.column_stack([outline, np.full(n, z0)]), np.column_stack([outline, np.full(n, z1)])])
    faces = [n, *range(n), n, *range(n, 2 * n)]
    for k in range(n):
        j = (k + 1) % n
        faces += [4, k, j, j + n, k + n]
    return pv.PolyData(points, faces=faces).triangulate().compute_normals(auto_orient_normals=True)


def _foot_outline(n: int = 60) -> np.ndarray:
    """Outline of a child's right foot, heel at -y and toes at +y, in meters."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    y = 0.1 * np.sin(t) + 0.02
    half = 0.031 + 0.009 * np.sin(t)
    x = half * np.cos(t) + 0.004 * np.sin(t) ** 2
    return np.column_stack([x, y])


SHOE_BASE = PLATFORM_Z[1] + 0.008 + 0.012
SHOE_Y = (-0.09, 0.12)


def _shoe_section(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half width and height of the shoe upper along its length."""
    u = (y - SHOE_Y[0]) / (SHOE_Y[1] - SHOE_Y[0])
    width = 0.036 * np.sqrt(np.clip(1 - (2 * u - 1) ** 8, 0, 1)) * (0.88 + 0.16 * np.sin(np.pi * np.clip(u, 0, 1) ** 0.8))
    height = np.interp(u, [0, 0.08, 0.35, 0.6, 0.85, 1], [0.035, 0.075, 0.07, 0.045, 0.032, 0.012])
    return width, height


def _shell(y: np.ndarray, grow: float = 0.0, nt: int = 40) -> pv.PolyData:
    width, height = _shoe_section(y)
    t = np.linspace(0, np.pi, nt)
    X = (width[:, None] + grow) * np.cos(t)[None, :]
    Z = SHOE_BASE + (height[:, None] + grow) * np.sin(t)[None, :] ** 0.8
    Y = np.repeat(y[:, None], nt, axis=1)
    return pv.StructuredGrid(X[:, :, None], Y[:, :, None], Z[:, :, None]).extract_surface(algorithm=None).triangulate()


def support_mesh() -> pv.PolyData:
    """Foot plate with heel cup and two padded straps."""
    plate = _prism(_foot_outline() * 1.12, PLATFORM_Z[1], PLATFORM_Z[1] + 0.008)
    cup = pv.Cylinder(center=(0, -0.078, PLATFORM_Z[1] + 0.025), direction=(0, 0, 1), height=0.034, radius=0.039, resolution=48, capping=False)
    cup = cup.clip("y", origin=(0, -0.07, 0), invert=True).extract_surface(algorithm=None).triangulate()
    support = plate.merge(cup)
    for y in (0.005, 0.07):
        support = support.merge(_shell(np.linspace(y - 0.011, y + 0.011, 4), grow=0.004))
    return support


def shoe_mesh() -> tuple[pv.PolyData, pv.PolyData]:
    """Child's shoe resting on the foot plate: upper and sole."""
    z0 = PLATFORM_Z[1] + 0.008
    upper = _shell(np.linspace(*SHOE_Y, 48))
    sole = _prism(_foot_outline() * np.array([1.18, 1.06]) + np.array([0, 0.006]), z0, z0 + 0.013)
    return upper, sole


def gear(radius: float, teeth: int, thickness: float, center) -> pv.PolyData:
    module = 2 * radius / teeth
    pitch = 2 * np.pi / teeth
    points = []
    for k in range(teeth):
        a = k * pitch
        for frac, r in ((0.0, radius - 1.25 * module), (0.18, radius + module), (0.42, radius + module), (0.6, radius - 1.25 * module)):
            points.append((r * np.cos(a + frac * pitch), r * np.sin(a + frac * pitch)))
    body = _prism(np.array(points), -thickness / 2, thickness / 2)
    return body.translate(center, inplace=False)


def base_meshes() -> dict[str, tuple[pv.PolyData, dict]]:
    """Static drive: plates, standoffs, central gears on concentric shafts, motors with pinions and encoders."""
    hexagon = lambda r: np.array([(r * np.cos(a), r * np.sin(a)) for a in np.arange(6) * np.pi / 3 + np.pi / 6])
    plates = _prism(hexagon(0.1), BASE_TOP - 0.012, BASE_TOP).merge(_prism(hexagon(0.108), BASE_BOTTOM - 0.012, BASE_BOTTOM))
    bearing = pv.Cylinder(center=(0, 0, BASE_TOP + 0.008), direction=(0, 0, 1), height=0.016, radius=0.026, resolution=48)
    plates = plates.merge(bearing.triangulate())
    rods = None
    for a in np.arange(4) * np.pi / 2 + np.pi / 4:
        rod = pv.Cylinder(center=(0.082 * np.cos(a), 0.082 * np.sin(a), (BASE_TOP + BASE_BOTTOM) / 2), direction=(0, 0, 1), height=BASE_TOP - BASE_BOTTOM, radius=0.0055, resolution=24)
        rods = rod if rods is None else rods.merge(rod)
    gears = steel = motors = encoders = None
    for k, (z, shaft_r, hub_r) in enumerate(zip(GEAR_Z, SHAFT_RADII, LEG_RADII)):
        a = np.pi / 2 + k * 2 * np.pi / 3
        mx, my = PINION_DISTANCE * np.cos(a), PINION_DISTANCE * np.sin(a)
        parts = [gear(0.033, 30, 0.01, (0, 0, z)), gear(0.017, 15, 0.01, (mx, my, z))]
        for p in parts:
            gears = p if gears is None else gears.merge(p)
        top = -hub_r - 0.008
        shaft = pv.Cylinder(center=(0, 0, (z + top) / 2), direction=(0, 0, 1), height=top - z, radius=shaft_r, resolution=36)
        motor_shaft = pv.Cylinder(center=(mx, my, (z + BASE_BOTTOM + 0.05) / 2), direction=(0, 0, 1), height=z - BASE_BOTTOM - 0.05, radius=0.0025)
        for p in (shaft, motor_shaft):
            steel = p if steel is None else steel.merge(p)
        body = pv.Cylinder(center=(mx, my, BASE_BOTTOM + 0.028), direction=(0, 0, 1), height=0.056, radius=0.0125, resolution=36)
        motors = body if motors is None else motors.merge(body)
        encoder = pv.Cylinder(center=(mx, my, BASE_BOTTOM - 0.05), direction=(0, 0, 1), height=0.076, radius=0.0125, resolution=36)
        encoders = encoder if encoders is None else encoders.merge(encoder)
    stand = pv.Cylinder(center=(0, 0, (BASE_BOTTOM + FLOOR) / 2), direction=(0, 0, 1), height=BASE_BOTTOM - FLOOR, radius=0.008)
    floor = pv.Cylinder(center=(0, 0, FLOOR - 0.008), direction=(0, 0, 1), height=0.016, radius=0.16, resolution=64)
    return {
        "plates": (plates, ALUMINIUM),
        "rods": (rods.triangulate(), BRASS),
        "gears": (gears, DARK_METAL),
        "shafts": (steel.triangulate(), STEEL),
        "motors": (motors.triangulate(), BLACK),
        "encoders": (encoders.triangulate(), RED),
        "stand": (stand.merge(floor).triangulate(), RUBBER),
    }


class RobotScene:
    """Robot drawn in a PyVista plotter; `update` moves it to new motor angles and orientation."""

    def __init__(self, plotter: pv.Plotter, robot: SphericalRobot | None = None, foot: bool = True):
        self.plotter = plotter
        self.robot = robot or SphericalRobot()
        self.actors: dict[str, pv.Actor] = {}
        self._axes_visible = False
        for name, (mesh, look) in base_meshes().items():
            self.plotter.add_mesh(mesh, smooth_shading=True, split_sharp_edges=True, name=name, **look)
        self.build_links()
        self.actors["platform"] = self.plotter.add_mesh(platform_mesh(self.robot), smooth_shading=True, split_sharp_edges=True, name="platform", **ALUMINIUM)
        self.actors["support"] = self.plotter.add_mesh(support_mesh(), smooth_shading=True, split_sharp_edges=True, name="support", **RUBBER)
        upper, sole = shoe_mesh()
        self.actors["foot"] = self.plotter.add_mesh(upper, smooth_shading=True, name="foot", **SHOE)
        self.actors["sole"] = self.plotter.add_mesh(sole, smooth_shading=True, split_sharp_edges=True, name="sole", **SOLE)
        self.set_foot_visible(foot)
        self.view_iso()

    def build_links(self) -> None:
        for i, radius in enumerate(LEG_RADII):
            for part, angle, hub in (("proximal", self.robot.alpha, True), ("distal", self.robot.beta, False)):
                body, caps = link_meshes(radius, angle, hub)
                self.actors[f"{part}{i}"] = self.plotter.add_mesh(
                    body, smooth_shading=True, split_sharp_edges=True, name=f"{part}{i}", reset_camera=False, **ALUMINIUM
                )
                self.actors[f"{part}{i}_caps"] = self.plotter.add_mesh(
                    caps, color=LEG_COLORS[i], smooth_shading=True, name=f"{part}{i}_caps", reset_camera=False
                )

    def set_robot(self, robot: SphericalRobot) -> None:
        self.robot = robot
        self.build_links()

    def update(self, theta, R: np.ndarray) -> None:
        u, w, v = self.robot.u, self.robot.w(theta), self.robot.v(R)
        for i in range(3):
            for part, frame in (("proximal", frame_between(u[i], w[i])), ("distal", frame_between(w[i], v[i]))):
                self.actors[f"{part}{i}"].user_matrix = _matrix(frame)
                self.actors[f"{part}{i}_caps"].user_matrix = _matrix(frame)
        for name in ("platform", "support", "foot", "sole"):
            self.actors[name].user_matrix = _matrix(R)
        if self._axes_visible:
            self._draw_axes(u, w, v, R)

    def set_foot_visible(self, visible: bool) -> None:
        self.actors["foot"].SetVisibility(visible)
        self.actors["sole"].SetVisibility(visible)

    def set_axes_visible(self, visible: bool) -> None:
        self._axes_visible = visible
        if not visible:
            for key in ("axes_u", "axes_w", "axes_v", "axes_n"):
                self.plotter.remove_actor(key)

    def _draw_axes(self, u, w, v, R) -> None:
        for key, vectors in (("axes_u", u[:1]), ("axes_w", w), ("axes_v", v)):
            arrows = None
            for d in vectors:
                arrow = pv.Arrow(start=(0, 0, 0), direction=d, scale=0.24, tip_length=0.12, tip_radius=0.025, shaft_radius=0.008)
                arrows = arrow if arrows is None else arrows.merge(arrow)
            self.plotter.add_mesh(arrows, color=AXIS_COLORS[key[-1]], name=key, reset_camera=False)
        normal = pv.Arrow(start=(0, 0, 0), direction=R[:, 2], scale=0.3, tip_length=0.1, tip_radius=0.02, shaft_radius=0.006)
        self.plotter.add_mesh(normal, color="#222222", name="axes_n", reset_camera=False)

    def set_trail(self, points: np.ndarray) -> None:
        if len(points) < 2:
            self.plotter.remove_actor("trail")
            return
        line = pv.lines_from_points(points)
        self.plotter.add_mesh(line, color="#e63946", line_width=3, name="trail", reset_camera=False)

    def view_iso(self) -> None:
        self.plotter.camera_position = [(0.78, -0.98, 0.16), (0, 0, -0.09), (0, 0, 1)]

    def view_front(self) -> None:
        self.plotter.camera_position = [(0, -1.1, 0.02), (0, 0, -0.07), (0, 0, 1)]

    def view_side(self) -> None:
        self.plotter.camera_position = [(1.1, 0, 0.02), (0, 0, -0.07), (0, 0, 1)]

    def view_top(self) -> None:
        self.plotter.camera_position = [(0, 0, 1.0), (0, 0, 0), (0, 1, 0)]


def _matrix(R: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R
    return M
