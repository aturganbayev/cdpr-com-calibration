"""Load all 51 Nov-2025 runs, extract dwells with Vicon pose, save output/realdata_dwells.npz."""
import time, numpy as np
from scipy.spatial.transform import Rotation
from realdata import list_runs, load_run
rows = {k: [] for k in ["tag", "npts", "run_idx", "k", "t0", "t1", "pos", "rotvec", "pos_std", "planned", "lengths", "ten_raw", "ten_filt", "ten_std", "nominal", "dldt_pre", "lag"]}
t_start = time.time()
for i, (tag, n, c, v) in enumerate(list_runs()):
    try:
        dw, info = load_run(tag, n, c, v)
    except Exception as e:
        print(f"{tag}: FAILED {e}", flush=True); continue
    for d in dw:
        rows["tag"].append(tag); rows["npts"].append(n); rows["run_idx"].append(i); rows["k"].append(d.k); rows["t0"].append(d.t0); rows["t1"].append(d.t1)
        rows["pos"].append(d.pos); rows["rotvec"].append(Rotation.from_matrix(d.rot).as_rotvec()); rows["pos_std"].append(d.pos_std)
        rows["planned"].append(d.planned if d.planned is not None else np.full(3, np.nan)); rows["lengths"].append(d.lengths)
        rows["ten_raw"].append(d.ten_raw); rows["ten_filt"].append(d.ten_filt); rows["ten_std"].append(d.ten_std); rows["nominal"].append(d.nominal)
        rows["dldt_pre"].append(d.dldt_pre); rows["lag"].append(info["lag_s"])
    print(f"{tag}: {len(dw)}/{info['n_cdpr']} dwells, lag {info['lag_s']:.2f} s  ({time.time()-t_start:.0f} s)", flush=True)
np.savez("output/realdata_dwells.npz", **{k: np.array(v) for k, v in rows.items()})
print("saved", len(rows["tag"]), "dwells")
