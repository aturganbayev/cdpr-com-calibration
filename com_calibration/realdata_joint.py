"""Joint CoM and tension-correction fits from force and moment balance (November 2025 runs, Vicon pose)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from realdata import geometry
from model import skew
G = 9.81; M = 3.70
D = np.load("output/realdata_dwells.npz", allow_pickle=True)
anch, att = geometry(10)
pos, planned, T, dl = D["pos"], D["planned"], D["ten_filt"], D["dldt_pre"]
R = Rotation.from_rotvec(D["rotvec"]).as_matrix()
rb = np.einsum("nij,kj->nki", R, att); l = anch[None] - pos[:, None, :] - rb; L = np.linalg.norm(l, axis=2); U = l / L[..., None]
dev_plan = np.linalg.norm(pos - planned, axis=1) * 1000; dev_len = np.sqrt(np.mean(((D["lengths"] - L) * 1000) ** 2, 1))
ok = D["nominal"].astype(bool) & np.isfinite(dev_plan) & (dev_plan < 20) & (dev_len < 15)
print(f"dwells: {len(ok)} total, {ok.sum()} kept after screening (|vicon-planned|<20 mm and length RMS<15 mm); dropped {(~ok).sum()}")
idx = np.flatnonzero(ok); N = len(idx)
pos, T, dl, R, rb, U, L = pos[idx], T[idx], dl[idx], R[idx], rb[idx], U[idx], L[idx]
runs = D["run_idx"][idx]; tags = D["tag"][idx]; npts = D["npts"][idx]
Mp = np.einsum("nki,nij->nkj", np.cross(rb, U), R)                      # moment arms, platform frame
gp = np.einsum("nji,j->ni", R, [0, 0, -G]); Hc = M * np.array([skew(g) for g in gp])   # moment regressor for c
Fw = np.einsum("nki,nk->ni", U, T)                                        # world-frame force sum of raw tensions
Up = np.einsum("nki,nij->nkj", U, R)                                      # unit vectors in platform frame
train = runs % 2 == 0; test = ~train
print(f"screened length residual: mean {np.mean((D['lengths'][idx]-L)*1000, 0).round(1)} mm, std {np.std((D['lengths'][idx]-L)*1000, 0).round(1)} mm")

def design(model, dims=2):
    """Six rows per dwell (force, moment; platform frame) for the model t_true_i = s_i*t_i - b_i(dir)."""
    cols, names = [], []
    # c enters only the moment rows
    for d in range(dims):
        cols.append(np.concatenate([np.zeros((N, 3)), -Hc[:, :, d]], axis=1)); names.append(f"c{'xyz'[d]}")
    if "s" in model:
        for i in range(8): cols.append(np.concatenate([Up[:, i] * T[:, i, None], Mp[:, i] * T[:, i, None]], axis=1)); names.append(f"s{i+1}")
    nb = 16 if "b16" in model else (8 if "b8" in model else 0)
    for i in range(8):
        if nb == 8: cols.append(-np.concatenate([Up[:, i], Mp[:, i]], axis=1)); names.append(f"b{i+1}")
        elif nb == 16:
            up = (dl[:, i] <= 0)[:, None]
            cols.append(-np.concatenate([Up[:, i], Mp[:, i]], axis=1) * up); names.append(f"b{i+1}in")
            cols.append(-np.concatenate([Up[:, i], Mp[:, i]], axis=1) * ~up); names.append(f"b{i+1}out")
    A = np.stack(cols, axis=2)                                             # (N,6,p)
    req_force = -M * gp                                                    # cables must supply -m g_p
    y = np.concatenate([req_force, np.zeros((N, 3))], axis=1)
    if "s" not in model: y = y - np.concatenate([np.einsum("nki,nk->ni", Up, T), np.einsum("nki,nk->ni", Mp, T)], axis=1)
    return A, y, names

def fit(model, dims=2, prior_s=0.2, prior_b=20.0, wF=1.0, wM=1.0):
    A, y, names = design(model, dims)
    w = np.array([wF] * 3 + [wM] * 3)                                     # row weights
    Atr = (A[train] * w[None, :, None]).reshape(-1, A.shape[2]); ytr = (y[train] * w).reshape(-1)
    # weak priors on s and b (ridge rows)
    P = []; q = []
    for j, nm in enumerate(names):
        if nm.startswith("s"): row = np.zeros(len(names)); row[j] = 1 / prior_s; P.append(row); q.append(1 / prior_s)
        if nm.startswith("b"): row = np.zeros(len(names)); row[j] = 1 / prior_b; P.append(row); q.append(0.0)
    if P: Atr = np.vstack([Atr, np.array(P)]); ytr = np.concatenate([ytr, q])
    x, *_ = np.linalg.lstsq(Atr, ytr, rcond=None)
    res = y - np.einsum("nrp,p->nr", A, x)                                 # unweighted residuals
    out = dict(zip(names, x))
    # covariance of c from the test rows
    Ate = (A[test] * w[None, :, None]).reshape(-1, A.shape[2]); rte = (res[test] * w).reshape(-1)
    s2 = rte @ rte / (len(rte) - len(x)); Pcov = s2 * np.linalg.pinv(Ate.T @ Ate)
    return out, res, Pcov, names

def implied_mass(model, out):
    Tc = T.copy()
    if "s" in model: Tc = Tc * np.array([out[f"s{i+1}"] for i in range(8)])
    for i in range(8):
        if f"b{i+1}" in out: Tc[:, i] -= out[f"b{i+1}"]
        if f"b{i+1}in" in out: Tc[:, i] -= np.where(dl[:, i] <= 0, out[f"b{i+1}in"], out[f"b{i+1}out"])
    return np.einsum("nki,nk->ni", U, Tc)[:, 2] / G, Tc

S = {"n_dwells": int(N), "n_runs": int(len(set(runs))), "mass_assumed": M}
results = {}
for model in ["none", "b8", "b16", "s_b16"]:
    out, res, Pc, names = fit(model)
    mi, Tc = implied_mass(model, out)
    fr = np.sqrt(np.mean(res[test][:, :3] ** 2)); mr = np.sqrt(np.mean(res[test][:, 3:] ** 2))
    cx, cy = out["cx"] * 1000, out["cy"] * 1000; sd = np.sqrt(np.diag(Pc)[:2]) * 1000
    # per-run CoM on the test runs
    pr = []
    for r_ in sorted(set(runs[test])):
        ii = np.flatnonzero(runs == r_); z = np.einsum("nkj,nk->nj", Mp[ii], Tc[ii]).reshape(-1); H = Hc[ii].reshape(-1, 3)[:, :2]
        pr.append(np.linalg.lstsq(H, z, rcond=None)[0] * 1000)
    pr = np.array(pr)
    results[model] = {"c_mm": [cx, cy], "sd_mm": sd.tolist(), "force_rms_test_N": float(fr), "moment_rms_test_Nm": float(mr),
                      "implied_mass_test": [float(mi[test].mean()), float(mi[test].std())], "per_run_test_mean_mm": pr.mean(0).tolist(), "per_run_test_std_mm": pr.std(0).tolist(),
                      "params": {k: float(v) for k, v in out.items()}}
    print(f"{model:6s}: c = ({cx:6.1f}, {cy:6.1f}) mm ± ({sd[0]:.1f}, {sd[1]:.1f}) | test force RMS {fr:5.2f} N, moment RMS {mr:5.3f} N·m | implied mass {mi[test].mean():.2f} ± {mi[test].std():.2f} kg | per-run c (test) mean ({pr.mean(0)[0]:.1f}, {pr.mean(0)[1]:.1f}) std ({pr.std(0)[0]:.1f}, {pr.std(0)[1]:.1f}) mm")
    if model in ("b16", "s_b16"):
        print("        bias reel-in [N]:", np.round([out[f'b{i+1}in'] for i in range(8)], 1), " pay-out:", np.round([out[f'b{i+1}out'] for i in range(8)], 1), ("  scale: " + str(np.round([out[f's{i+1}'] for i in range(8)], 2))) if "s" in model else "")
S["models"] = results
# 3D fit: c_z is not determined at ~1 deg tilt
out3, res3, Pc3, _ = fit("s_b16", dims=3); print(f"3D with s_b16: c = {np.round([out3['cx']*1000, out3['cy']*1000, out3['cz']*1000],1)} mm ± {np.round(np.sqrt(np.diag(Pc3)[:3])*1000,1)} mm  (c_z not usable: tilt ~1 deg)")
S["c3d_s_b16_mm"] = [out3["cx"]*1000, out3["cy"]*1000, out3["cz"]*1000]; S["c3d_sd_mm"] = (np.sqrt(np.diag(Pc3)[:3])*1000).tolist()
# mass sensitivity
for m_alt in (3.3, 4.0):
    M_save = M; M = m_alt; Hc = M * np.array([skew(g) for g in gp]); o, *_ = fit("s_b16"); S.setdefault("mass_sensitivity_mm", {})[str(m_alt)] = [o["cx"]*1000, o["cy"]*1000]; M = M_save; Hc = M * np.array([skew(g) for g in gp])
print("mass sensitivity (s_b16):", {k: np.round(v, 1).tolist() for k, v in S["mass_sensitivity_mm"].items()})

# figure
best = "s_b16"; out = {k: v for k, v in results[best]["params"].items()}
mi0, _ = implied_mass("none", {}); mi1, Tc = implied_mass(best, out)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
axs[0].hist(mi0, bins=40, alpha=0.7, label="raw torque tensions"); axs[0].hist(mi1[test], bins=40, alpha=0.7, label="corrected (held-out runs)")
axs[0].axvline(M, color="k", ls="--", label="assumed 3.70 kg"); axs[0].set(xlabel="implied mass from force balance [kg]", ylabel="dwells", title="force balance, 1,4xx dwells"); axs[0].legend(fontsize=7)
x = np.arange(1, 9)
axs[1].bar(x - 0.2, [out[f"b{i+1}in"] for i in range(8)], 0.4, label="bias, cable reeling in / holding"); axs[1].bar(x + 0.2, [out[f"b{i+1}out"] for i in range(8)], 0.4, label="bias, cable paying out")
axs[1].set(xlabel="cable", ylabel="fitted tension bias [N]", title="per-cable, direction-dependent bias"); axs[1].legend(fontsize=7)
ax2 = axs[1].twinx(); ax2.plot(x, [out[f"s{i+1}"] for i in range(8)], "k.", ms=7); ax2.set_ylabel("fitted scale (dots)"); ax2.set_ylim(0.5, 1.5); ax2.grid(False)
cols = {10: "#1f77b4", 20: "#ff7f0e", 30: "#2ca02c", 40: "#d62728", 50: "#9467bd"}
for r_ in sorted(set(runs)):
    ii = np.flatnonzero(runs == r_); z = np.einsum("nkj,nk->nj", Mp[ii], Tc[ii]).reshape(-1); H = Hc[ii].reshape(-1, 3)[:, :2]
    c_r = np.linalg.lstsq(H, z, rcond=None)[0] * 1000
    axs[2].plot(c_r[0], c_r[1], "o" if test[ii[0]] else "x", color=cols[int(npts[ii[0]])], ms=5, alpha=0.85)
axs[2].plot(*results[best]["c_mm"], "k*", ms=13, label=f"joint estimate ({results[best]['c_mm'][0]:.0f}, {results[best]['c_mm'][1]:.0f}) mm")
for n_, col in cols.items(): axs[2].plot([], [], "o", color=col, label=f"{n_}-pt runs")
axs[2].plot([], [], "kx", label="training runs (correction fit)")
axs[2].set(xlabel="$c_x$ [mm]", ylabel="$c_y$ [mm]", title="horizontal CoM per run, corrected tensions"); axs[2].legend(fontsize=6); axs[2].axis("equal")
fig.tight_layout(); fig.savefig("output/figR1_realdata_com.png"); plt.close(fig)
json.dump(S, open("output/realdata_joint_summary.json", "w"), indent=1); print("saved output/figR1_realdata_com.png, output/realdata_joint_summary.json")
