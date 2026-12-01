# com_calibration

| File | Contents |
|---|---|
| `model.py` | Cable geometry, structure matrix, gravity wrench, static tension distribution, static residual |
| `estimators.py` | CoM with a given pose (linear WLS), pose solver, joint CoM and pose estimator, CDOP/PDOP/ODOP |
| `synth.py` | Dwell pose sets and synthetic measurements |
| `test_model.py`, `smoke.py` | Model checks; one end-to-end run |
| `run_study.py`, `fix_figs.py`, `fig4b.py`, `relabel_figs.py` | Simulation figures and `output/summary*.json` |
| `realdata.py`, `realdata_cache.py` | Loaders for the November 2025 robot and Vicon logs; cache of all runs |
| `realdata_analysis.py`, `realdata_joint.py`, `realdata_final.py` | November 2025 analysis: tension-bias models, CoM, bootstrap, pose from cable lengths |
| `make_diagrams.py`, `make_diagram_3d.py` | Report diagrams |
| `output/` | Figures and result summaries |

Robot data (the log folder is set by `DRIVE` in `realdata.py`):

```bash
python3 realdata_cache.py
python3 realdata_analysis.py
python3 realdata_joint.py
python3 realdata_final.py
```
