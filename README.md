# ankle-rehab-robot-sim

Simulation lab for a spherical 3-RRR coaxial parallel robot that moves the ankle of children with cerebral palsy through dorsiflexion/plantarflexion and eversion/inversion. It is the Python version of my undergraduate thesis (Universidad Tecnológica de Bolívar, 2021, with Angie Vitola), originally simulated in MATLAB.

![Lab](docs/media/lab.gif)

## Run it

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```bash
git clone https://github.com/DuvanMarrugo14/ankle-rehab-robot-sim.git
cd ankle-rehab-robot-sim
uv run ankle-lab
```

Pick a mode in the left panel:

- **Therapy path:** plays a session built from the ankle range of one of six children.
- **Ankle angles:** you move the foot and the robot solves the inverse kinematics.
- **Motor angles:** you move the motors and it solves the forward kinematics.

You can also change the link sizes and the working mode, and watch the motor angles, speeds and torques, the isotropy and the workspace map update live.

| | |
|---|---|
| ![Dorsiflexion](docs/media/therapy-dorsiflexion.gif) | ![Eversion](docs/media/therapy-eversion.gif) |
| Dorsiflexion/plantarflexion, children 1 and 5 | Eversion/inversion, child 6 |
| ![Inverse kinematics](docs/media/inverse-kinematics.gif) | ![Forward kinematics](docs/media/forward-kinematics.gif) |
| Inverse kinematics with the joint axes | Forward kinematics |
| ![Link design](docs/media/link-design.gif) | ![Working modes](docs/media/working-modes.gif) |
| Proximal arc from 45° to 75° | The eight working modes |

## Results

The robot has a proximal arc α = 60°, a distal arc β = 90° and three coaxial motors. Each therapy path lasts 15 s: the foot starts flat, reaches the maximum dorsiflexion and eversion, then the maximum plantarflexion and inversion, and returns flat. Every third of the path is a cubic that starts and ends at rest.

| Child | Age | Cerebral palsy | Range (dorsi / plantar / ever / inver) | Motor range | Peak motor speed | Peak torque | Lowest isotropy |
|---|---|---|---|---|---|---|---|
| 1 | 8 | no | 27.9° / 38.9° / 13.4° / 14.5° | 39.0° | 0.25 rad/s | 0.85 N m | 0.21 |
| 2 | 9 | no | 28.1° / 39.1° / 14.5° / 15.1° | 39.2° | 0.25 rad/s | 0.87 N m | 0.21 |
| 3 | 9 | no | 28.6° / 40.1° / 14.9° / 16.3° | 39.2° | 0.26 rad/s | 0.90 N m | 0.20 |
| 4 | 10 | no | 29.1° / 42.3° / 15.6° / 17.5° | 39.9° | 0.27 rad/s | 0.95 N m | 0.19 |
| 5 | 11 | no | 29.2° / 45.1° / 16.7° / 20.5° | 44.2° | 0.29 rad/s | 1.00 N m | 0.18 |
| 6 | 12 | yes | 27.2° / 38.5° / 14.8° / 15.5° | 37.7° | 0.25 rad/s | 0.86 N m | 0.21 |

- **No collisions or singularities:** every session stays at least 74° between legs (the limit is 15°).
- **Inverse and forward kinematics agree:** they give back the same orientation to machine precision.
- **Forward kinematics matches the thesis:** it finds the eight assembly modes of table 4.4 within 0.001.
- **Dynamics:** motor power matches the rate of change of energy, using the CAD mass data of the thesis.

Link sizes trade dexterity for reach. GCI is the global conditioning index; reach is the share of ankle poses the robot can get to, from -80° to 80° of dorsiflexion and -60° to 60° of eversion.

| α | β | GCI | Reach | Peak torque, child 5 |
|---|---|---|---|---|
| 45° | 90° | 0.49 | 34 % | 0.24 N m |
| 60° | 90° | 0.23 | 63 % | 1.00 N m |
| 75° | 90° | 0.09 | 89 % | 138 N m |

## Citation

```bibtex
@thesis{marrugo2021ankle,
  author  = {Marrugo Tob{\'o}n, Duv{\'a}n Andr{\'e}s and Vitola Palomino, Angie Liliana},
  title   = {Design, Construction and Implementation in Simulation of a Parallel Spherical 3-RRR Robot
             for Therapeutic Assistance in the Rehabilitation of Ankle Injuries in Infants with Cerebral Palsy},
  school  = {Universidad Tecnol{\'o}gica de Bol{\'i}var},
  address = {Cartagena, Colombia},
  type    = {Undergraduate thesis, Mechatronics Engineering},
  year    = {2021},
  url     = {https://utb.alma.exlibrisgroup.com/view/delivery/57UTB_INST/1217206930005731}
}
```

Papers from this work:

- D. Marrugo, A. Vitola, J. L. Villa and M. Rodelo, "Kinematic and Workspace Analysis of Spherical 3RRR Coaxial Parallel Robot Based on Screw Theory," *2020 IX International Congress of Mechatronics Engineering and Automation (CIIMA)*, Cartagena, Colombia, 2020, pp. 1-6. [doi:10.1109/CIIMA50553.2020.9290317](https://doi.org/10.1109/CIIMA50553.2020.9290317)
- D. Marrugo, A. Vitola, J. L. Villa and M. Rodelo, "Design, Assembly and Working Modes of Spherical 3-RRR Coaxial Parallel Robot," *2021 IEEE 5th Colombian Conference on Automatic Control (CCAC)*, Ibagué, Colombia, 2021. [doi:10.1109/CCAC51819.2021.9633325](https://doi.org/10.1109/CCAC51819.2021.9633325)
- D. Marrugo-Tobón, C. Romero-Mercado, K. Mendoza-Vanegas, L. Magre-Colorado and Y. Y. Rios, "Ergonomic Portable Measuring System Designed to Assist Patients with Metacarpal Injuries," *2020 IX International Congress of Mechatronics Engineering and Automation (CIIMA)*, Cartagena, Colombia, 2020, pp. 1-6. [doi:10.1109/CIIMA50553.2020.9290299](https://doi.org/10.1109/CIIMA50553.2020.9290299). The ankle ranges were recorded with the measuring system from this paper.

## License

[MIT](LICENSE)
