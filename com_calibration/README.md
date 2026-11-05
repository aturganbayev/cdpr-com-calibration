# com_calibration — center-of-mass self-calibration for SPARKY (simulation)

Standalone NumPy/SciPy implementation of the static CoM estimator described in
`../Methodology_CoM_Estimation.md`. Reads the robot geometry directly from
`../SPARKY/sparky_config.json` (anchors = `stands`, attachments = `attachment_points`,
mass = `payload_mass`, tension bounds), accepting both the flat layout and the sectioned
`critical_for_trajectory` layout introduced on October 23, 2026 (same merge rule as
`SPARC/SPARC-SIM/cdpr_package/helpers/robot_config.py`). `model.config_hash()` gives the
file's SHA-256 for provenance; results in `output/` were produced with SPARKY 79bf522 (5545e1ceb5961930…). No dependency on `cdpr_package`, so it runs on the
system Python 3.10 with numpy, scipy, matplotlib.

| File | Contents |
|---|---|
| `model.py` | Cable vectors, structure matrix (SPARC-SIM conventions), gravity wrench with CoM, feasible static tension distribution (SLSQP), static residual, moment arms |
| `estimators.py` | Stage A (pose known, linear WLS), inner-loop pose solver (loop closure only or + static balance, Levenberg–Marquardt), Stage B (joint CoM + N poses, Gauss–Newton/LM on block-assembled normal equations), design covariance with CDOP/PDOP/ODOP |
| `synth.py` | Dwell pose sets (grid × level / ±tilt about x and y), feasibility filter, synthetic measurements with length noise, tension noise, bias, scale, Vicon noise |
| `test_model.py` | Sign and observability sanity checks (run first) |
| `smoke.py` | One end-to-end run of Stage A and Stage B |
| `run_study.py` | Figures 1–5 and `output/summary.json` (fig 3 takes several minutes) |
| `fix_figs.py` | Regenerates figures 2 and 4 with the final layout; `output/summary_fix.json` |

Run:

```bash
cd com_calibration
python3 test_model.py
python3 smoke.py
python3 run_study.py      # ~10 min
python3 fix_figs.py
```

Assumptions, as agreed with the advisor: geometry and mass known exactly; unknowns are the
CoM (and optionally per-cable tension biases) plus the pose at each dwell; measurements are
cable lengths (σ = 0.5 mm) and torque-derived tensions (σ = 0.5–5 N); gravity-only statics.
True CoM in all studies: (30, −20, 40) mm in the platform frame.
