"""Kinematics of the spherical 3-RRR coaxial parallel robot."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HOME_MODE = (-1, -1, -1)
WORKING_MODES = tuple(product((-1, 1), repeat=3))


class Unreachable(ValueError):
    pass


def rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def foot_orientation(dorsiflexion: float, eversion: float, abduction: float = 0.0) -> np.ndarray:
    """Platform orientation for ankle angles in degrees.

    Dorsiflexion turns the toes (+y) up about x, eversion tilts the sole about y and
    abduction turns the foot about the platform normal.
    """
    d, e, a = np.radians([dorsiflexion, eversion, abduction])
    return rot_z(a) @ rot_y(e) @ rot_x(d)


def foot_angles(R: np.ndarray) -> np.ndarray:
    """Inverse of `foot_orientation`: (dorsiflexion, eversion, abduction) in degrees."""
    abduction, eversion, dorsiflexion = Rotation.from_matrix(R).as_euler("ZYX", degrees=True)
    return np.array([dorsiflexion, eversion, abduction])


@dataclass
class SphericalRobot:
    """Coaxial spherical 3-RRR robot.

    alpha and beta are the arc angles of the proximal and distal links, delta the angle
    between the platform joint axes and the platform normal. All joint axes pass through
    the center of rotation O. The actuated axes are coaxial and point down (u = -z).
    Motor angles are in radians; in the home pose every motor reads -90 degrees.
    """

    alpha: float = np.pi / 3
    beta: float = np.pi / 2
    delta: float = np.pi / 2
    min_leg_gap: float = np.radians(15)
    eta: np.ndarray = field(default_factory=lambda: np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3]))

    @property
    def u(self) -> np.ndarray:
        return np.tile([0.0, 0.0, -1.0], (3, 1))

    @property
    def v_home(self) -> np.ndarray:
        s, c = np.sin(self.delta), np.cos(self.delta)
        return np.stack([np.sin(self.eta) * s, np.cos(self.eta) * s, np.full(3, c)], axis=1)

    @property
    def platform_angle(self) -> float:
        """Angle between two platform joint axes (zeta in the thesis)."""
        return 2 * np.arcsin(np.sin(self.delta) * np.cos(np.pi / 6))

    def w(self, theta) -> np.ndarray:
        """Axes of the joints between proximal and distal links, one row per leg."""
        phi = np.asarray(theta, dtype=float) + self.eta
        sa, ca = np.sin(self.alpha), np.cos(self.alpha)
        return np.stack([np.sin(phi) * sa, np.cos(phi) * sa, np.full(3, -ca)], axis=1)

    def v(self, R: np.ndarray) -> np.ndarray:
        """Axes of the platform joints, one row per leg."""
        return self.v_home @ np.asarray(R).T

    def inverse_leg(self, R: np.ndarray) -> np.ndarray:
        """Both solutions of every leg, shape (3, 2): column 0 for branch -1, column 1 for +1."""
        v = self.v(R)
        sa = np.sin(self.alpha)
        p, q = sa * v[:, 0], sa * v[:, 1]
        rhs = np.cos(self.beta) + np.cos(self.alpha) * v[:, 2]
        rho = np.hypot(p, q)
        ratio = np.divide(rhs, rho, out=np.full(3, np.inf), where=rho > 1e-12)
        if np.any(np.abs(ratio) > 1 + 1e-12):
            legs = [i + 1 for i in np.flatnonzero(np.abs(ratio) > 1 + 1e-12)]
            raise Unreachable(f"orientation is outside the workspace of leg {', '.join(map(str, legs))}")
        spread = np.arccos(np.clip(ratio, -1, 1))
        center = np.arctan2(p, q)
        phi = np.stack([center - spread, center + spread], axis=1)
        return _wrap(phi - self.eta[:, None])

    def inverse(self, R: np.ndarray, mode=HOME_MODE) -> np.ndarray:
        """Motor angles for a platform orientation and working mode (one sign per leg)."""
        both = self.inverse_leg(R)
        return np.array([both[i, 0 if s < 0 else 1] for i, s in enumerate(mode)])

    def inverse_all(self, R: np.ndarray) -> dict[tuple[int, int, int], np.ndarray]:
        """The eight working modes."""
        both = self.inverse_leg(R)
        return {m: np.array([both[i, 0 if s < 0 else 1] for i, s in enumerate(m)]) for m in WORKING_MODES}

    def constraints(self, theta, R: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", self.w(theta), self.v(R)) - np.cos(self.beta)

    def forward(self, theta, guess: np.ndarray | None = None, tol: float = 1e-10) -> np.ndarray:
        """Platform orientation for motor angles, starting the search from `guess`.

        The answer is the assembly mode the robot is already in when `guess` is the
        previous orientation, which is how a trajectory keeps one assembly mode.
        """
        x0 = Rotation.from_matrix(np.eye(3) if guess is None else guess).as_rotvec()
        w = self.w(theta)

        def residual(x):
            return np.einsum("ij,ij->i", w, self.v(Rotation.from_rotvec(x).as_matrix())) - np.cos(self.beta)

        result = least_squares(residual, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if np.max(np.abs(result.fun)) > tol:
            raise Unreachable("the legs cannot be closed for these motor angles")
        return Rotation.from_rotvec(result.x).as_matrix()

    def forward_all(self, theta, tries: int = 200, seed: int = 0) -> list[np.ndarray]:
        """Every assembly mode found from random starts (at most eight)."""
        rng = np.random.default_rng(seed)
        found: list[np.ndarray] = []
        for start in Rotation.random(tries, random_state=rng):
            try:
                R = self.forward(theta, start.as_matrix())
            except Unreachable:
                continue
            if not any(np.allclose(R, other, atol=1e-6) for other in found):
                found.append(R)
            if len(found) == 8:
                break
        return found

    def assembly(self, theta, R: np.ndarray) -> str:
        """Side of every distal link, 'l' or 'r', as in the thesis (l-l-l is the prototype)."""
        side = np.einsum("ij,ij->i", np.cross(self.u, self.w(theta)), self.v(R))
        return "-".join("l" if s > 0 else "r" for s in side)

    def jacobians(self, theta, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A and B with A @ omega = B @ theta_dot."""
        w, v = self.w(theta), self.v(R)
        A = np.cross(w, v)
        B = np.diag(np.einsum("ij,ij->i", np.cross(self.u, w), v))
        return A, B

    def jacobian(self, theta, R: np.ndarray) -> np.ndarray:
        """Platform angular velocity per motor speed: omega = J @ theta_dot."""
        A, B = self.jacobians(theta, R)
        return np.linalg.solve(A, B)

    def singularity(self, theta, R: np.ndarray) -> dict[str, float]:
        """How far the pose is from each kind of singularity (0 means singular)."""
        A, B = self.jacobians(theta, R)
        return {
            "serial": float(np.min(np.abs(np.diag(B)))),
            "parallel": float(abs(np.linalg.det(A))),
        }

    def leg_gap(self, theta) -> float:
        """Smallest angle between two proximal links around the shared motor axis."""
        phi = np.asarray(theta) + self.eta
        gaps = [abs(_wrap(phi[i] - phi[j])) for i, j in ((0, 1), (1, 2), (2, 0))]
        return float(min(gaps))

    def collides(self, theta) -> bool:
        return self.leg_gap(theta) < self.min_leg_gap


def indices(J: np.ndarray) -> dict[str, float]:
    """Performance indices of a Jacobian."""
    s = np.linalg.svd(J, compute_uv=False)
    return {
        "manipulability": float(abs(np.linalg.det(J))),
        "isotropy": float(s[-1] / s[0]) if s[0] > 0 else 0.0,
        "condition": float(s[0] / s[-1]) if s[-1] > 1e-15 else np.inf,
    }


def _wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi
