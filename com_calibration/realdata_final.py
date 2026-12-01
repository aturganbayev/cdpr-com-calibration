"""Final November 2025 results: bootstrap over runs, bench cross-check, pose from cable lengths (no Vicon)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from realdata import geometry
from model import Robot, skew
from estimators import solve_pose
G = 9.81; M = 3.70
D = np.load("output/realdata_dwells.npz", allow_pickle=True); anch, att = geometry(10)
pos0, T, dl = D["pos"], D["ten_filt"], D["dldt_pre"]; R0 = Rotation.from_rotvec(D["rotvec"]).as_matrix()
def geom(pos, R):
    rb = np.einsum("nij,kj->nki", R, att); l = anch[None] - pos[:, None, :] - rb; L = np.linalg.norm(l, axis=2); U = l / L[..., None]
    return L, U, np.einsum("nki,nij->nkj", np.cross(rb, U), R), np.einsum("nki,nij->nkj", U, R), np.einsum("nji,j->ni", R, [0, 0, -G])
L, U, Mp, Up, gp = geom(pos0, R0)
ok = D["nominal"].astype(bool) & (np.linalg.norm(pos0 - D["planned"], axis=1) * 1000 < 20) & (np.sqrt(np.mean(((D["lengths"] - L) * 1000) ** 2, 1)) < 15)
idx = np.flatnonzero(ok); N = len(idx); runs = D["run_idx"][idx]; npts = D["npts"][idx]; lengths = D["lengths"][idx]
pos0, R0, T, dl = pos0[idx], R0[idx], T[idx], dl[idx]

def fit_b16(pos, R, sub=None, prior_b=20.0, scale_prior=None):
    """Joint least squares for [cx, cy, (scale), b_in(8), b_out(8)] on force and moment rows. Returns (x, residuals)."""
    L, U, Mp, Up, gp = geom(pos, R); n = len(pos); Hc = M * np.array([skew(g) for g in gp])
    cols = [np.concatenate([np.zeros((n, 3)), -Hc[:, :, d]], 1) for d in range(2)]
    if scale_prior is not None:
        cols.append(np.concatenate([np.einsum("nki,nk->ni", Up, T[:n] if sub is None else T), np.einsum("nki,nk->ni", Mp, T[:n] if sub is None else T)], 1))  # one common scale
    Tt = T if sub is None else T
    for i in range(8):
        up = (dl[:, i] <= 0)[:, None]; base = -np.concatenate([Up[:, i], Mp[:, i]], 1)
        cols += [base * up, base * ~up]
    A = np.stack(cols, 2); y = np.concatenate([-M * gp, np.zeros((n, 3))], 1)
    if scale_prior is None: y = y - np.concatenate([np.einsum("nki,nk->ni", Up, Tt), np.einsum("nki,nk->ni", Mp, Tt)], 1)
    rows = np.arange(n) if sub is None else sub
    Ar = A[rows].reshape(-1, A.shape[2]); yr = y[rows].reshape(-1)
    p = A.shape[2]; P = np.zeros((p, p)); q = np.zeros(p)
    for j in range(2 + (1 if scale_prior is not None else 0), p): P[j, j] = 1 / prior_b
    if scale_prior is not None: P[2, 2] = 1 / scale_prior; q[2] = 1 / scale_prior
    x, *_ = np.linalg.lstsq(np.vstack([Ar, P]), np.concatenate([yr, q]), rcond=None)
    res = y - np.einsum("nrp,p->nr", A, x)
    return x, res

S = {"n_dwells": int(N), "n_runs": int(len(set(runs))), "mass_assumed": M}
# 1. direction-dependent bias, all dwells (Vicon pose)
x, res = fit_b16(pos0, R0); S["b16_all"] = {"c_mm": (x[:2] * 1000).tolist(), "b_in": x[2:18:2].tolist(), "b_out": x[3:18:2].tolist(), "force_rms_N": float(np.sqrt(np.mean(res[:, :3] ** 2))), "moment_rms_Nm": float(np.sqrt(np.mean(res[:, 3:] ** 2)))}
print(f"b16, all {N} dwells (Vicon pose): c = {np.round(x[:2]*1000,1)} mm | force RMS {S['b16_all']['force_rms_N']:.2f} N, moment RMS {S['b16_all']['moment_rms_Nm']:.3f} N·m")
# 2. bootstrap over runs
rng = np.random.default_rng(0); uruns = sorted(set(runs)); boots = []
for b in range(300):
    pick = rng.choice(uruns, len(uruns), replace=True); sub = np.concatenate([np.flatnonzero(runs == r_) for r_ in pick])
    xb, _ = fit_b16(pos0, R0, sub=sub); boots.append(xb[:2] * 1000)
boots = np.array(boots); S["bootstrap_mm"] = {"mean": boots.mean(0).tolist(), "std": boots.std(0).tolist(), "p2.5": np.percentile(boots, 2.5, 0).tolist(), "p97.5": np.percentile(boots, 97.5, 0).tolist()}
print(f"bootstrap over runs (300): c = {np.round(boots.mean(0),1)} mm, std {np.round(boots.std(0),1)} mm, 95% [{np.round(np.percentile(boots,2.5,0),1)} .. {np.round(np.percentile(boots,97.5,0),1)}]")
# 3. common-scale and no-correction variants
xs, ress = fit_b16(pos0, R0, scale_prior=0.3); S["s1_b16"] = {"c_mm": (xs[:2] * 1000).tolist(), "scale": float(xs[2]), "force_rms_N": float(np.sqrt(np.mean(ress[:, :3] ** 2))), "moment_rms_Nm": float(np.sqrt(np.mean(ress[:, 3:] ** 2)))}
print(f"common scale + b16: c = {np.round(xs[:2]*1000,1)} mm, scale {xs[2]:.2f}, force RMS {S['s1_b16']['force_rms_N']:.2f} N")
Lg, Ug, Mpg, Upg, gpg = geom(pos0, R0); Hc = M * np.array([skew(g) for g in gpg]); z = np.einsum("nkj,nk->nj", Mpg, T).reshape(-1)
c0 = np.linalg.lstsq(Hc.reshape(-1, 3)[:, :2], z, rcond=None)[0] * 1000; S["none"] = {"c_mm": c0.tolist()}; print(f"no correction: c = {np.round(c0,1)} mm")
# 4. pose from cable lengths only (no Vicon)
robot = Robot(anch, att, M, 2, 100); posL = np.zeros_like(pos0); RL = np.zeros_like(R0); its = []
for n in range(N):
    rho0 = np.concatenate([D["planned"][idx[n]], [0, 0, 0]])                       # start from the commanded pose
    r = solve_pose(robot, rho0, lengths[n], None, np.zeros(3), 0.0005, 1.0); posL[n] = r.rho[:3]; RL[n] = Rotation.from_euler("xyz", r.rho[3:]).as_matrix(); its.append(r.iterations)
dp = np.linalg.norm(posL - pos0, axis=1) * 1000
xl, resl = fit_b16(posL, RL); S["b16_pose_from_lengths"] = {"c_mm": (xl[:2] * 1000).tolist(), "pose_vs_vicon_rms_mm": float(np.sqrt(np.mean(dp ** 2))), "pose_vs_vicon_median_mm": float(np.median(dp)), "force_rms_N": float(np.sqrt(np.mean(resl[:, :3] ** 2))), "moment_rms_Nm": float(np.sqrt(np.mean(resl[:, 3:] ** 2)))}
print(f"pose from lengths (no Vicon): FK vs Vicon RMS {np.sqrt(np.mean(dp**2)):.1f} mm (median {np.median(dp):.1f}); c = {np.round(xl[:2]*1000,1)} mm | force RMS {S['b16_pose_from_lengths']['force_rms_N']:.2f} N")
# 5. bench cross-check, motor 1: reported vs true tension [N]
bench_raise = np.array([[12.0, 18.9], [19.9, 27.0], [65.5, 72.1]]); bench_lower = np.array([[13.0, 11.1], [31.1, 27.4], [57.1, 52.5]])
S["bench_motor1"] = {"raise_err_N": (bench_raise[:, 1] - bench_raise[:, 0]).tolist(), "lower_err_N": (bench_lower[:, 1] - bench_lower[:, 0]).tolist(), "fitted_cable1_in": float(x[2]), "fitted_cable1_out": float(x[3])}
print(f"bench motor 1: raising error {np.round(bench_raise[:,1]-bench_raise[:,0],1)} N, lowering error {np.round(bench_lower[:,1]-bench_lower[:,0],1)} N  |  fitted cable 1: reel-in {x[2]:+.1f} N, pay-out {x[3]:+.1f} N")

# figures
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
mi0 = np.einsum("nki,nk->ni", Ug, T)[:, 2] / G
Tc = T.copy()
for i in range(8): Tc[:, i] -= np.where(dl[:, i] <= 0, x[2 + 2 * i], x[3 + 2 * i])
mi1 = np.einsum("nki,nk->ni", Ug, Tc)[:, 2] / G
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
axs[0].hist(mi0, bins=40, alpha=0.7, label="raw torque tensions"); axs[0].hist(mi1, bins=40, alpha=0.7, label="after direction-dependent bias")
axs[0].axvline(M, color="k", ls="--", label="assumed mass 3.70 kg"); axs[0].set(xlabel="implied mass from force balance [kg]", ylabel="dwells", title=f"force balance, {N} dwells"); axs[0].legend(fontsize=7)
xx = np.arange(1, 9)
axs[1].bar(xx - 0.2, x[2:18:2], 0.4, label="cable was reeling in"); axs[1].bar(xx + 0.2, x[3:18:2], 0.4, label="cable was paying out")
axs[1].errorbar([1 - 0.2, 1 + 0.2], [np.mean(bench_raise[:, 1] - bench_raise[:, 0]), np.mean(bench_lower[:, 1] - bench_lower[:, 0])], fmt="k_", ms=14, mew=2, label="bench test, motor 1 (Apr 2026)")
axs[1].set(xlabel="cable", ylabel="tension reading error [N]", title="per-cable tension bias (bench: black)"); axs[1].legend(fontsize=7)
cols = {10: "#1f77b4", 20: "#ff7f0e", 30: "#2ca02c", 40: "#d62728", 50: "#9467bd"}
for r_ in uruns:
    ii = np.flatnonzero(runs == r_); zz = np.einsum("nkj,nk->nj", Mpg[ii], Tc[ii]).reshape(-1); H = Hc[ii].reshape(-1, 3)[:, :2]
    cr = np.linalg.lstsq(H, zz, rcond=None)[0] * 1000; axs[2].plot(cr[0], cr[1], "o", color=cols[int(npts[ii[0]])], ms=5, alpha=0.85)
axs[2].plot(x[0] * 1000, x[1] * 1000, "k*", ms=13, label=f"all runs: ({x[0]*1000:.0f}, {x[1]*1000:.0f}) mm")
th = np.linspace(0, 2 * np.pi, 100); axs[2].plot(x[0] * 1000 + 2 * boots.std(0)[0] * np.cos(th), x[1] * 1000 + 2 * boots.std(0)[1] * np.sin(th), "k--", lw=1, label="bootstrap 2σ")
for n_, col in cols.items(): axs[2].plot([], [], "o", color=col, label=f"{n_}-pt runs")
axs[2].set(xlabel="$c_x$ [mm]", ylabel="$c_y$ [mm]", title="horizontal CoM per run, corrected tensions"); axs[2].legend(fontsize=6, loc="lower left"); axs[2].axis("equal")
fig.tight_layout(); fig.savefig("output/figR1_realdata_com.png"); plt.close(fig)
json.dump(S, open("output/realdata_final_summary.json", "w"), indent=1); print("saved")
