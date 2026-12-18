"""Inverse dynamics of the robot by virtual power over its seven moving bodies."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ankle_robot.robot import SphericalRobot

GRAVITY = np.array([0.0, 0.0, -9.81])


@dataclass
class MassProperties:
    """Mass data of the prototype, taken from its CAD model (thesis tables 7.1 to 7.3).

    platform_inertia is expressed in the platform frame and distal_inertia in the frame
    (w, v, w x v) of each distal link, both about the center of rotation.
    """

    platform_inertia: np.ndarray = field(default_factory=lambda: np.array([
        [1.36935, 0.0, 0.010676],
        [0.0, 2.74807, 0.0],
        [0.010676, 0.0, 1.381683],
    ]))
    distal_inertia: np.ndarray = field(default_factory=lambda: np.array([
        [0.102276, -0.0525372, 0.044431],
        [-0.0525372, 0.152158, -0.029021],
        [0.044431, -0.029021, 0.13601],
    ]))
    proximal_inertia: float = 0.00081062
    proximal_mass: float = 0.1741
    distal_mass: float = 0.07962
    proximal_center: float = 0.084
    distal_center: float = 0.069


@dataclass
class Bodies:
    """Angular velocity Jacobians, inertia tensors and centers of mass in the base frame."""

    jacobians: list[np.ndarray]
    inertias: list[np.ndarray]
    centers: list[np.ndarray]
    masses: list[float]


def bodies(robot: SphericalRobot, theta, R: np.ndarray, mass: MassProperties) -> Bodies:
    u, w, v = robot.u, robot.w(theta), robot.v(R)
    J = robot.jacobian(theta, R)
    jacobians, inertias, centers, masses = [], [], [], []

    jacobians.append(J)
    inertias.append(R @ mass.platform_inertia @ R.T)
    centers.append(np.zeros(3))
    masses.append(0.0)

    for i in range(3):
        Jp = np.zeros((3, 3))
        Jp[:, i] = u[i]
        jacobians.append(Jp)
        inertias.append(mass.proximal_inertia * np.outer(u[i], u[i]))
        centers.append(mass.proximal_center * _unit(u[i] + w[i]))
        masses.append(mass.proximal_mass)

        Jd = np.zeros((3, 3))
        basis = np.stack([w[i], -v[i]], axis=1)
        for k in range(3):
            omega_input = J[:, k] - (u[i] if k == i else 0)
            rates, *_ = np.linalg.lstsq(basis, omega_input, rcond=None)
            Jd[:, k] = (u[i] if k == i else 0) + rates[0] * w[i]
        e3 = _unit(np.cross(w[i], v[i]))
        frame = np.stack([w[i], np.cross(e3, w[i]), e3], axis=1)
        jacobians.append(Jd)
        inertias.append(frame @ mass.distal_inertia @ frame.T)
        centers.append(mass.distal_center * _unit(w[i] + v[i]))
        masses.append(mass.distal_mass)
    return Bodies(jacobians, inertias, centers, masses)


def motor_torques(
    robot: SphericalRobot,
    theta: np.ndarray,
    rotations: np.ndarray,
    theta_dot: np.ndarray,
    dt: float,
    mass: MassProperties | None = None,
    payload: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Motor torques [N m] and the total energy [J] along a sampled motion.

    payload is an optional moment [N m] the foot applies on the platform at every sample.
    """
    mass = mass or MassProperties()
    n = len(theta)
    sampled = [bodies(robot, theta[k], rotations[k], mass) for k in range(n)]
    omegas = np.array([[Jb @ theta_dot[k] for Jb in sampled[k].jacobians] for k in range(n)])
    alphas = np.gradient(omegas, dt, axis=0)
    torques = np.zeros((n, 3))
    energy = np.zeros(n)
    for k, body in enumerate(sampled):
        torques[k], energy[k] = torque_and_energy(body, omegas[k], alphas[k])
        if payload is not None:
            torques[k] -= body.jacobians[0].T @ payload[k]
    return torques, energy


def torque_and_energy(body: Bodies, omegas, alphas) -> tuple[np.ndarray, float]:
    """Motor torques and total energy for the angular velocities and accelerations of every body."""
    torque = np.zeros(3)
    energy = 0.0
    for Jb, I, c, m, w_b, a_b in zip(body.jacobians, body.inertias, body.centers, body.masses, omegas, alphas):
        torque += Jb.T @ (I @ a_b + np.cross(w_b, I @ w_b) - np.cross(c, m * GRAVITY))
        energy += 0.5 * w_b @ I @ w_b - m * GRAVITY @ c
    return torque, float(energy)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)
