"""Command line: run a therapy session without the lab and print or plot the result."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ankle_robot.robot import SphericalRobot, Unreachable
from ankle_robot.simulation import simulate
from ankle_robot.therapy import INFANTS, MOTIONS, therapy_path

MOTION_NAMES = {"combined": MOTIONS[0], "dorsiflexion": MOTIONS[1], "eversion": MOTIONS[2]}


def plot_session(session, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    t = session.t
    axes[0, 0].plot(t, session.foot[:, 0], label="dorsiflexion")
    axes[0, 0].plot(t, session.foot[:, 1], label="eversion")
    axes[0, 0].set_ylabel("ankle angle [deg]")
    axes[0, 1].plot(t, np.degrees(session.theta), label=["motor 1", "motor 2", "motor 3"])
    axes[0, 1].set_ylabel("motor angle [deg]")
    axes[1, 0].plot(t, session.theta_dot, label=["motor 1", "motor 2", "motor 3"])
    axes[1, 0].set_ylabel("motor speed [rad/s]")
    axes[1, 1].plot(t, session.torque, label=["motor 1", "motor 2", "motor 3"])
    axes[1, 1].set_ylabel("motor torque [N m]")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("t [s]")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ankle-sim", description="Run a therapy session for one of the six children.")
    parser.add_argument("--infant", type=int, default=1, choices=range(1, 7), help="Child from the thesis data set.")
    parser.add_argument("--motion", choices=list(MOTION_NAMES), default="combined")
    parser.add_argument("--period", type=float, default=15.0, help="Seconds per cycle.")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--abduction", type=float, default=0.0, help="Constant abduction [deg].")
    parser.add_argument("--alpha", type=float, default=60.0, help="Proximal arc [deg].")
    parser.add_argument("--beta", type=float, default=90.0, help="Distal arc [deg].")
    parser.add_argument("--plot", metavar="PNG", help="Save the curves to an image.")
    args = parser.parse_args(argv)

    robot = SphericalRobot(alpha=np.radians(args.alpha), beta=np.radians(args.beta))
    infant = list(INFANTS.values())[args.infant - 1]
    path = therapy_path(infant, MOTION_NAMES[args.motion], args.period, args.cycles, args.abduction)
    try:
        session = simulate(robot, path)
    except Unreachable as exc:
        raise SystemExit(f"The robot cannot follow this path: {exc}")
    print(f"{infant.name}, {infant.age} years, {MOTION_NAMES[args.motion].lower()}")
    for key, value in session.summary().items():
        print(f"  {key:<26} {value:.4g}")
    if args.plot:
        plot_session(session, args.plot)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
