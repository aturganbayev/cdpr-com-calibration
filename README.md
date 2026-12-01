# Center-of-Mass Self-Calibration for a Cable-Driven Parallel Robot

M.S. Robotics Plan B project, University of Minnesota (ARDC Lab, advisor Prof. Ryan J. Caverly).

Estimates the center of mass (CoM) of the SPARKY eight-cable platform from the robot's own
measurements at static dwells: cable lengths from the winch encoders and cable tensions from
motor torque.

## Method

- Loop closure (8 equations per dwell) gives the pose from the cable lengths.
- Static balance (6 equations per dwell) gives the CoM; the moment balance is linear in the CoM.
- A level platform cannot show the vertical CoM component, so tilted dwells are needed.
- All poses and the CoM are estimated jointly by Gauss-Newton with Levenberg-Marquardt damping.

## Run

Python 3.10+ with numpy, scipy, matplotlib (pandas for the robot-data scripts). The robot
geometry comes from the lab's [SPARKY](https://github.com/ARDCLab/SPARKY) repository, cloned
into this folder (`SPARKY/sparky_config.json`; the figures were made with commit `79bf522`).

```bash
cd com_calibration
python3 test_model.py      # model checks
python3 smoke.py           # one end-to-end run
python3 run_study.py       # simulation figures, 10-30 min
python3 fix_figs.py
python3 fig4b.py
python3 relabel_figs.py
```

The robot-data scripts need the lab's logs, which are not in this repository.
File list: [com_calibration/README.md](com_calibration/README.md).

## Results

Simulation, true CoM (30, -20, 40) mm:

- Joint estimation of pose and CoM matches the estimate with a given pose within 1 mm for
  tension noise from 0.5 to 5 N.
- With 15 deg tilt, 2 N tension noise and 90 dwells, the predicted uncertainty is about 2.5 mm
  horizontally and 10 mm vertically.
- With torque-derived tensions, the static equations do not change the pose; they give the CoM.
- A per-cable tension bias cannot be estimated from this pose set and does not average out.

Robot data, November 2025 (50 runs, 1378 level dwells, 3.7 kg platform):

- Raw tensions do not satisfy the force balance (implied mass 3.65 +/- 1.80 kg). A per-cable
  bias that depends on the winding direction brings it to 3.70 +/- 0.27 kg.
- Horizontal CoM: (-18, -14) mm with the Vicon pose, (-25, -8) mm with the pose from cable
  lengths alone. The vertical component is not observable from level dwells.
