import numpy as np

import ankle_robot as ar

print(f"{'alpha':>6} {'beta':>6} {'GCI':>7} {'reachable':>10} {'peak torque':>12}")
for alpha in (45, 60, 75):
    for beta in (75, 90, 105):
        robot = ar.SphericalRobot(alpha=np.radians(alpha), beta=np.radians(beta))
        grid = ar.workspace_map(robot, np.linspace(-80, 80, 41), np.linspace(-60, 60, 31))
        try:
            torque = f"{np.abs(ar.simulate(robot, ar.therapy_path('Infant 5')).torque).max():.3f}"
        except ar.Unreachable:
            torque = "-"
        print(f"{alpha:>6} {beta:>6} {ar.global_conditioning_index(grid):>7.3f} {np.isfinite(grid).mean():>10.0%} {torque:>12}")
