"""First pass on the November 2025 runs: force-only tension models, length residuals, length-only pose versus Vicon."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from realdata import geometry
from model import Robot, skew
from estimators import solve_pose

G = 9.81; M_ASSUMED = 3.70
D = np.load("output/realdata_dwells.npz", allow_pickle=True)
ok = D["nominal"].astype(bool) & np.isfinite(D["planned"]).all(1) & np.isfinite(D["ten_filt"]).all(1)
sel = {k: D[k][ok] for k in D.files}; N = ok.sum()
anch, att = geometry(10)
robot = Robot(anch, att, M_ASSUMED, 2.0, 100.0, name="Nov-2025 geometry")
print(f"dwells: {N} nominal of {len(ok)} ({len(set(sel['tag']))} runs)")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
S = {"n_dwells": int(N), "n_runs": len(set(sel["tag"])), "mass_assumed": M_ASSUMED}

# per-dwell geometry from the Vicon pose
R = Rotation.from_rotvec(sel["rotvec"]).as_matrix()                 # (N,3,3)
rb = np.einsum("nij,kj->nki", R, att)                                # R b_i  (N,8,3)
l = anch[None] - sel["pos"][:, None, :] - rb; L = np.linalg.norm(l, axis=2); U = l / L[..., None]   # unit vectors, world
Mp = np.einsum("nki,nij->nkj", np.cross(rb, U), R)                   # moment arms, platform frame (N,8,3)
gp = np.einsum("nji,j->ni", R, np.array([0, 0, -G]))                 # gravity in platform frame (N,3)
T = sel["ten_filt"]; dl = sel["dldt_pre"]
tilt = np.rad2deg(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
S["tilt_deg"] = {"min": float(tilt.min()), "median": float(np.median(tilt)), "max": float(tilt.max())}
S["vicon_minus_planned_mm"] = float(np.mean(np.linalg.norm(sel["pos"] - sel["planned"], axis=1)) * 1000)

# 1. force balance and tension-correction models (CoM-free)
W = M_ASSUMED * G * np.array([0, 0, 1.0])
def force_design(model):
    """Force rows (3 per dwell) for the model t_true_i = s_i*t_i - b_i(dir)."""
    cols = []
    if "s" in model: cols += [U[:, i, :] * T[:, i, None] for i in range(8)]                 # scale columns
    if "b8" in model: cols += [-U[:, i, :] for i in range(8)]
    if "b16" in model:
        for i in range(8):
            up = (dl[:, i] <= 0)[:, None]                                                      # reeling in or holding
            cols += [-U[:, i, :] * up, -U[:, i, :] * (~up)]
    A = np.concatenate([c[:, :, None] for c in cols], axis=2) if cols else np.zeros((N, 3, 0))  # (N,3,p)
    y = np.repeat(W[None], N, 0) - (0 if "s" in model else np.einsum("nki,nk->ni", U, T))      # rhs
    return A.reshape(-1, A.shape[2]), y.reshape(-1)
runs = np.array(sel["run_idx"]); train = runs % 2 == 0; test = ~train
rows3 = np.repeat(train, 3)
F0 = np.einsum("nki,nk->ni", U, T)                                   # uncorrected cable force sum
S["force_models"] = {}
best = None
for model in ["none", "b8", "b16", "s_b8", "s_b16"]:
    if model == "none":
        res = (F0 - W); x = None
    else:
        A, y = force_design(model); x, *_ = np.linalg.lstsq(A[rows3], y[rows3], rcond=None)
        res = (y - A @ x).reshape(N, 3) * -1        # residual = achieved - required
    rms_tr = np.sqrt(np.mean(res[train] ** 2, 0)); rms_te = np.sqrt(np.mean(res[test] ** 2, 0))
    S["force_models"][model] = {"n_par": 0 if x is None else int(len(x)), "rms_train_N": rms_tr.tolist(), "rms_test_N": rms_te.tolist(), "x": None if x is None else x.tolist()}
    print(f"force model {model:6s}: params {0 if x is None else len(x):2d}  RMS residual train {np.round(rms_tr,2)} N  test {np.round(rms_te,2)} N")
    if model == "s_b16": best = (model, x)
# corrected tensions, model fitted on the train runs
def correct(T, model, x):
    Tc = T.copy(); p = 0
    if "s" in model: Tc = Tc * x[p:p + 8]; p += 8
    if "b8" in model: Tc = Tc - x[p:p + 8]; p += 8
    if "b16" in model:
        for i in range(8):
            up = dl[:, i] <= 0; Tc[:, i] -= np.where(up, x[p], x[p + 1]); p += 2
    return Tc
Tc = correct(T, *best)
m_impl0 = F0[:, 2] / G; m_impl1 = np.einsum("nki,nk->ni", U, Tc)[:, 2] / G
S["implied_mass"] = {"raw_mean": float(m_impl0.mean()), "raw_std": float(m_impl0.std()), "corr_test_mean": float(m_impl1[test].mean()), "corr_test_std": float(m_impl1[test].std())}
print(f"implied mass: raw {m_impl0.mean():.2f} ± {m_impl0.std():.2f} kg;  corrected (test runs) {m_impl1[test].mean():.2f} ± {m_impl1[test].std():.2f} kg;  min tension raw {T.min():.1f} N")

# 2. CoM from the moment balance (pose from Vicon)
def com_fit(Tuse, idx, dims=2):
    H = M_ASSUMED * np.array([skew(g) for g in gp[idx]])             # (n,3,3)
    z = np.einsum("nkj,nk->nj", Mp[idx], Tuse[idx])
    Hs, zs = H.reshape(-1, 3)[:, :dims], z.reshape(-1)
    c, *_ = np.linalg.lstsq(Hs, zs, rcond=None); r = zs - Hs @ c
    s2 = r @ r / (len(zs) - dims); P = s2 * np.linalg.inv(Hs.T @ Hs)
    return c, np.sqrt(np.diag(P)), np.linalg.svd(Hs, compute_uv=False), np.sqrt(np.mean(r ** 2))
allidx = np.arange(N)
for label, Tuse in (("uncorrected", T), ("corrected", Tc)):
    c2, sd2, sv2, rr2 = com_fit(Tuse, allidx, 2); c3, sd3, sv3, rr3 = com_fit(Tuse, allidx, 3)
    print(f"CoM ({label:11s}) 2D: cx,cy = {np.round(c2*1000,1)} mm ± {np.round(sd2*1000,1)}  moment resid {rr2:.2f} N·m | 3D: {np.round(c3*1000,1)} ± {np.round(sd3*1000,1)} mm, sing.values {np.round(sv3,1)}")
    S[f"com_{label}"] = {"c2_mm": (c2*1000).tolist(), "sd2_mm": (sd2*1000).tolist(), "c3_mm": (c3*1000).tolist(), "sd3_mm": (sd3*1000).tolist(), "sv3": sv3.tolist(), "moment_rms_Nm": float(rr2)}
# per-run estimates
per_run = []
for r_ in sorted(set(runs)):
    idx = np.flatnonzero(runs == r_)
    if len(idx) < 8: continue
    c_u, _, _, _ = com_fit(T, idx, 2); c_c, _, _, _ = com_fit(Tc, idx, 2)
    per_run.append({"run": int(r_), "tag": str(sel["tag"][idx[0]]), "npts": int(sel["npts"][idx[0]]), "train": bool(train[idx[0]]), "c_uncorr_mm": (c_u*1000).tolist(), "c_corr_mm": (c_c*1000).tolist(), "n": int(len(idx))})
S["per_run"] = per_run
cu = np.array([p["c_uncorr_mm"] for p in per_run]); cc = np.array([p["c_corr_mm"] for p in per_run]); te = np.array([not p["train"] for p in per_run])
print(f"per-run CoM scatter (std over runs): uncorrected {np.round(cu.std(0),1)} mm, corrected (test runs) {np.round(cc[te].std(0),1)} mm; corrected test mean {np.round(cc[te].mean(0),1)} mm")
S["per_run_std_mm"] = {"uncorrected": cu.std(0).tolist(), "corrected_test": cc[te].std(0).tolist(), "corrected_test_mean": cc[te].mean(0).tolist()}
# mass sensitivity
for m_alt in (3.3, 4.0):
    Hm = m_alt * np.array([skew(g) for g in gp]); z = np.einsum("nkj,nk->nj", Mp, Tc)
    c_alt, *_ = np.linalg.lstsq(Hm.reshape(-1, 3)[:, :2], z.reshape(-1), rcond=None)
    S.setdefault("mass_sensitivity_mm", {})[str(m_alt)] = (c_alt*1000).tolist()

# 3. loop closure vs Vicon: length residuals and FK pose error
Lmodel = L                                                            # lengths implied by the Vicon pose
dL = sel["lengths"] - Lmodel                                          # logged minus Vicon-implied
S["length_bias_mm"] = {"mean_per_cable": (dL.mean(0)*1000).tolist(), "std_per_cable": (dL.std(0)*1000).tolist()}
print("length residual (logged - Vicon-implied) per cable, mean [mm]:", np.round(dL.mean(0)*1000, 1), " std:", np.round(dL.std(0)*1000, 1))
fk_err_p, fk_err_o = [], []
for n in range(0, N, max(1, N // 300)):                              # ~300 dwells
    rho0 = np.concatenate([sel["pos"][n], Rotation.from_matrix(R[n]).as_euler("xyz")])
    r = solve_pose(robot, rho0 + np.array([0.01, -0.01, 0.01, 0.02, -0.02, 0.02]), sel["lengths"][n], None, np.zeros(3), 0.0005, 1.0)
    fk_err_p.append(np.linalg.norm(r.rho[:3] - sel["pos"][n])); fk_err_o.append(np.rad2deg(np.linalg.norm((Rotation.from_euler("xyz", r.rho[3:]) * Rotation.from_matrix(R[n]).inv()).as_rotvec())))
fk_err_p, fk_err_o = np.array(fk_err_p) * 1000, np.array(fk_err_o)
S["fk_vs_vicon"] = {"pos_rms_mm": float(np.sqrt(np.mean(fk_err_p**2))), "pos_max_mm": float(fk_err_p.max()), "ori_rms_deg": float(np.sqrt(np.mean(fk_err_o**2)))}
print(f"FK from logged lengths vs Vicon: position RMS {S['fk_vs_vicon']['pos_rms_mm']:.1f} mm (max {fk_err_p.max():.1f}), orientation RMS {S['fk_vs_vicon']['ori_rms_deg']:.2f} deg")

# figures
fig, axs = plt.subplots(1, 3, figsize=(11, 3.1))
axs[0].hist(m_impl0, bins=40, alpha=0.7, label="raw torque tensions"); axs[0].hist(m_impl1[test], bins=40, alpha=0.7, label="after per-cable scale+bias (test runs)")
axs[0].axvline(M_ASSUMED, color="k", ls="--", label="assumed mass 3.70 kg"); axs[0].set(xlabel="implied mass  Σ tᵢuᵢ·ẑ / g  [kg]", ylabel="dwells", title="force balance check"); axs[0].legend(fontsize=7)
x = np.arange(1, 9); xs = best[1]
axs[1].bar(x - 0.2, xs[8:24:2], 0.4, label="bias, cable reeling in / holding [N]"); axs[1].bar(x + 0.2, xs[9:24:2], 0.4, label="bias, cable paying out [N]")
axs[1].set(xlabel="cable", ylabel="fitted bias [N]", title="direction-dependent tension bias"); axs[1].legend(fontsize=7)
ax2 = axs[1].twinx(); ax2.plot(x, xs[:8], "k.", label="scale"); ax2.set_ylabel("fitted scale"); ax2.grid(False)
cols = {10: "#1f77b4", 20: "#ff7f0e", 30: "#2ca02c", 40: "#d62728", 50: "#9467bd"}
for p in per_run:
    axs[2].plot(*p["c_corr_mm"], "o" if not p["train"] else "x", color=cols[p["npts"]], ms=5, alpha=0.8)
axs[2].plot(*S["com_corrected"]["c2_mm"], "k*", ms=12, label="pooled estimate")
for npts_, col in cols.items(): axs[2].plot([], [], "o", color=col, label=f"{npts_}-pt runs")
axs[2].plot([], [], "kx", label="train runs (used for tension fit)")
axs[2].set(xlabel="$c_x$ [mm]", ylabel="$c_y$ [mm]", title="per-run horizontal CoM, corrected tensions"); axs[2].legend(fontsize=6); axs[2].axis("equal")
fig.tight_layout(); fig.savefig("output/figR1_realdata_com.png"); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
axs[0].boxplot([dL[:, i] * 1000 for i in range(8)], labels=[str(i) for i in x]); axs[0].set(xlabel="cable", ylabel="logged − Vicon-implied length [mm]", title="cable-length residuals (homing bias + geometry)")
axs[1].hist(fk_err_p, bins=30, color="#7f7f7f"); axs[1].set(xlabel="|FK(lengths) − Vicon| [mm]", ylabel="dwells", title=f"loop-closure pose vs Vicon, RMS {S['fk_vs_vicon']['pos_rms_mm']:.1f} mm")
fig.tight_layout(); fig.savefig("output/figR2_realdata_lengths.png"); plt.close(fig)
json.dump(S, open("output/realdata_summary.json", "w"), indent=1); print("saved figures and output/realdata_summary.json")
