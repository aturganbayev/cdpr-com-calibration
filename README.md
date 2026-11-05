# Center-of-Mass Self-Calibration for a Cable-Driven Parallel Robot

M.S. Robotics Plan B capstone (University of Minnesota, ARDC Lab, advisor Prof. R. J. Caverly).
Identifies the center of mass of the suspended eight-cable SPARKY platform from the robot's
own measurements: cable lengths from winch encoders and cable tensions from motor torque,
using static equilibrium inside the lab's inner-loop/outer-loop self-calibration framework.

## Contents

| Path | What it is |
|---|---|
| `com_calibration/` | Simulation code (NumPy/SciPy): static model, estimators, synthetic data, study scripts, figures in `output/` |
| `report/` | LaTeX results report (`Results_CoM_Simulation.tex`, compiled PDF) |
| `Methodology_CoM_Estimation.md` | Method description: model, identifiability, estimator, validation plan |
| `tools/md2pdf.py` | Markdown-to-PDF converter used for the planning documents |

The lab's repositories (SPARC, SPARKY, SPARC-SIM, ...) and the lab's data are not part of this
repository. The code reads the robot geometry from a sibling checkout of
[ARDCLab/SPARKY](https://github.com/ARDCLab/SPARKY) at `../SPARKY/sparky_config.json`.

## Method in brief

At rest the eight cable tensions must balance the platform weight in force and in moment. The
moment balance about the platform origin is linear in the center of mass,
`M_p = m [g_p]_x c`, where `g_p` is gravity in the platform frame. The cross-product matrix has
rank two, so a level platform cannot reveal the vertical component; tilted dwells are required.

Two estimators share one model:

- pose given (Vicon) and the CoM solved by linear weighted least squares, used as a diagnostic;
- pose at every dwell and the CoM estimated jointly from lengths and tensions by Gauss-Newton
  with Levenberg-Marquardt damping (self-calibration), with PDOP, ODOP, and a CoM dilution of
  precision read from the covariance.

## Run

Requires Python 3.10+ with numpy, scipy, matplotlib, and a SPARKY checkout beside this folder.

```bash
cd com_calibration
python3 test_model.py        # sign and observability checks
python3 smoke.py             # one end-to-end run (~10 s, longer if the CPU is busy)
python3 run_study.py         # all figures, ~10-30 min; writes output/
python3 fix_figs.py          # final layout of figures 2 and 4
python3 relabel_figs.py      # figure labels used in the report
```

Build the report (TeX Live):

```bash
cd report
latexmk -pdf Results_CoM_Simulation.tex
latexmk -c
```

## Results so far (simulation, true CoM 30, -20, 40 mm)

- Joint pose-and-CoM estimation matches the Vicon-aided estimate within 1 mm at every tension
  noise level from 0.5 to 5 N; converges in 9-14 iterations from a zero guess.
- Level dwells leave the vertical CoM unobservable; at 15 deg tilt, 2 N tension noise, and 90
  dwells the predicted uncertainty is about 2.5 mm horizontal and 10 mm vertical.
- Static-balance rows do not change the pose estimate with torque-derived tensions; they
  determine the CoM only.
- The reported covariance is consistent (chi-square test over 300 trials).
- Tension bias does not average out and cannot be co-estimated from this pose set; it must be
  removed by bench calibration.

## Publishing to GitHub

The repository is initialized and the files are staged but nothing is committed. To publish:

```bash
cd "/home/gifty4/Desktop/Capstone Project"

# 1. review what is staged
git status --short

# 2. first commit
git commit -m "Center-of-mass self-calibration: simulation code, methodology, and results report"

# 3. create an empty repository on github.com (no README, no .gitignore), then connect it
git remote add origin git@github.com:<your-username>/cdpr-com-calibration.git
git branch -M main

# 4. push
git push -u origin main
```

Later changes:

```bash
git add -A
git commit -m "<what changed>"
git push
```
