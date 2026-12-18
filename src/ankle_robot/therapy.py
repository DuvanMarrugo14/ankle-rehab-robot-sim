"""Therapy paths from the ankle ranges measured in six children."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MOTIONS = ("Combined", "Dorsiflexion / plantarflexion", "Eversion / inversion")


@dataclass(frozen=True)
class Infant:
    name: str
    age: int
    cerebral_palsy: bool
    dorsiflexion: float
    plantarflexion: float
    eversion: float
    inversion: float


INFANTS = {
    infant.name: infant
    for infant in [
        Infant("Infant 1", 8, False, 27.9, 38.9, 13.4, 14.5),
        Infant("Infant 2", 9, False, 28.1, 39.1, 14.5, 15.1),
        Infant("Infant 3", 9, False, 28.6, 40.1, 14.9, 16.3),
        Infant("Infant 4", 10, False, 29.1, 42.3, 15.6, 17.5),
        Infant("Infant 5", 11, False, 29.2, 45.1, 16.7, 20.5),
        Infant("Infant 6", 12, True, 27.2, 38.5, 14.8, 15.5),
    ]
}


def cubic_through(knots_t, knots_y, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic segments between knots with zero speed at every knot: position, speed, acceleration."""
    knots_t, knots_y = np.asarray(knots_t, float), np.asarray(knots_y, float)
    t = np.clip(np.asarray(t, float), knots_t[0], knots_t[-1])
    k = np.clip(np.searchsorted(knots_t, t, side="right") - 1, 0, len(knots_t) - 2)
    t0, t1 = knots_t[k], knots_t[k + 1]
    y0, y1 = knots_y[k], knots_y[k + 1]
    h = t1 - t0
    s = (t - t0) / h
    dy = y1 - y0
    position = y0 + dy * (3 * s**2 - 2 * s**3)
    speed = dy * (6 * s - 6 * s**2) / h
    acceleration = dy * (6 - 12 * s) / h**2
    return position, speed, acceleration


@dataclass
class FootPath:
    """Ankle angles in degrees and their rates over time."""

    t: np.ndarray
    angles: np.ndarray
    rates: np.ndarray
    accelerations: np.ndarray


def therapy_path(
    infant: Infant | str = "Infant 1",
    motion: str = "Combined",
    period: float = 15.0,
    cycles: int = 1,
    abduction: float = 0.0,
    dt: float = 0.02,
) -> FootPath:
    """One therapy session: 0 -> dorsiflexion/eversion -> plantarflexion/inversion -> 0, repeated.

    Each third of the period is a cubic that starts and ends at rest, as in the thesis.
    """
    if isinstance(infant, str):
        infant = INFANTS[infant]
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {MOTIONS}")
    knots_t = np.array([0, 1, 2, 3]) * period / 3
    pitch = [0, infant.dorsiflexion, -infant.plantarflexion, 0]
    roll = [0, infant.eversion, -infant.inversion, 0]
    if motion == MOTIONS[1]:
        roll = [0, 0, 0, 0]
    elif motion == MOTIONS[2]:
        pitch = [0, 0, 0, 0]
    t = np.arange(0, period * cycles + dt / 2, dt)
    local = np.where((t > 0) & np.isclose(t % period, 0), period, t % period)
    columns = [cubic_through(knots_t, knots, local) for knots in (pitch, roll)]
    angles = np.stack([columns[0][0], columns[1][0], np.full_like(t, abduction)], axis=1)
    rates = np.stack([columns[0][1], columns[1][1], np.zeros_like(t)], axis=1)
    accelerations = np.stack([columns[0][2], columns[1][2], np.zeros_like(t)], axis=1)
    return FootPath(t, angles, rates, accelerations)
