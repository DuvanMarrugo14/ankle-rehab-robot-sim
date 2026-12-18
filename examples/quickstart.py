import numpy as np

import ankle_robot as ar

robot = ar.SphericalRobot()

R = ar.foot_orientation(dorsiflexion=20, eversion=-10)
theta = robot.inverse(R)
print("motor angles [deg]:", np.degrees(theta).round(2))

R_back = robot.forward(theta, guess=np.eye(3))
print("ankle angles back [deg]:", ar.foot_angles(R_back).round(4))

J = robot.jacobian(theta, R)
print("indices:", {k: round(v, 3) for k, v in ar.indices(J).items()})

session = ar.simulate(robot, ar.therapy_path("Infant 6", cycles=2))
print("session:", {k: round(v, 4) for k, v in session.summary().items()})
