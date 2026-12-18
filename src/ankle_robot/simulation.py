"""Run a therapy path through inverse kinematics, forward kinematics, Jacobian and dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ankle_robot.dynamics import MassProperties, motor_torques
from ankle_robot.robot import HOME_MODE, SphericalRobot, Unreachable, foot_orientation, indices
from ankle_robot.therapy import FootPath


@dataclass
class Session:
    t: np.ndarray
    foot: np.ndarray
    rotations: np.ndarray
    theta: np.ndarray
    theta_dot: np.ndarray
    omega: np.ndarray
    isotropy: np.ndarray
    manipulability: np.ndarray
    leg_gap: np.ndarray
    forward_error: np.ndarray
    torque: np.ndarray
    energy: np.ndarray

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    def summary(self) -> dict[str, float]:
        return {
            "duration [s]": float(self.t[-1]),
            "motor range [deg]": float(np.ptp(np.degrees(self.theta), axis=0).max()),
            "peak motor speed [rad/s]": float(np.abs(self.theta_dot).max()),
            "peak torque [N m]": float(np.abs(self.torque).max()),
            "lowest isotropy": float(self.isotropy.min()),
            "smallest leg gap [deg]": float(np.degrees(self.leg_gap.min())),
            "IK/FK error [rad]": float(self.forward_error.max()),
        }


def simulate(
    robot: SphericalRobot,
    path: FootPath,
    mode=HOME_MODE,
    mass: MassProperties | None = None,
) -> Session:
    """Solve every sample of the path; raises Unreachable if the robot cannot follow it."""
    t = path.t
    dt = float(t[1] - t[0])
    rotations = np.array([foot_orientation(*angles) for angles in path.angles])
    theta = np.array([robot.inverse(R, mode) for R in rotations])
    theta = np.unwrap(theta, axis=0)
    theta_dot = np.gradient(theta, dt, axis=0)

    isotropy, manipulability, gaps, errors, omegas = [], [], [], [], []
    R_fk = rotations[0]
    for k, R in enumerate(rotations):
        J = robot.jacobian(theta[k], R)
        idx = indices(J)
        isotropy.append(idx["isotropy"])
        manipulability.append(idx["manipulability"])
        gaps.append(robot.leg_gap(theta[k]))
        omegas.append(J @ theta_dot[k])
        R_fk = robot.forward(theta[k], R_fk)
        errors.append(Rotation.from_matrix(R_fk @ R.T).magnitude())
    gaps = np.array(gaps)
    if np.any(gaps < robot.min_leg_gap):
        k = int(np.argmax(gaps < robot.min_leg_gap))
        raise Unreachable(f"proximal links get closer than {np.degrees(robot.min_leg_gap):.0f} deg at t = {t[k]:.2f} s")

    torque, energy = motor_torques(robot, theta, rotations, theta_dot, dt, mass)
    return Session(
        t=t,
        foot=path.angles,
        rotations=rotations,
        theta=theta,
        theta_dot=theta_dot,
        omega=np.array(omegas),
        isotropy=np.array(isotropy),
        manipulability=np.array(manipulability),
        leg_gap=gaps,
        forward_error=np.array(errors),
        torque=torque,
        energy=energy,
    )


def workspace_map(
    robot: SphericalRobot,
    dorsiflexion=np.linspace(-50, 50, 101),
    eversion=np.linspace(-30, 30, 61),
    abduction: float = 0.0,
    mode=HOME_MODE,
) -> np.ndarray:
    """Isotropy over a grid of ankle angles, NaN where the robot cannot go. Shape (eversion, dorsiflexion)."""
    out = np.full((len(eversion), len(dorsiflexion)), np.nan)
    for i, e in enumerate(eversion):
        for j, d in enumerate(dorsiflexion):
            R = foot_orientation(d, e, abduction)
            try:
                theta = robot.inverse(R, mode)
            except Unreachable:
                continue
            if robot.collides(theta):
                continue
            out[i, j] = indices(robot.jacobian(theta, R))["isotropy"]
    return out


def global_conditioning_index(isotropy_map: np.ndarray) -> float:
    """Mean of the reciprocal condition number over the reachable part of a workspace map."""
    values = isotropy_map[np.isfinite(isotropy_map)]
    return float(values.mean()) if values.size else 0.0
