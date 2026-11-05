"""Simulation study for CoM self-calibration on SPARKY. Writes figures and a JSON summary to output/."""
import json, time, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2

from model import Robot, G
from synth import dwell_poses, feasible, generate
from estimators import stage_a, stage_b, solve_pose, information_cdop

OUT = "output"
robot = Robot.from_config("../SPARKY/sparky_config.json")
c_true = np.array([0.03, -0.02, 0.04])
SL = 0.0005
rng = np.random.default_rng(2026)
summary = {"config": robot.name, "mass_kg": robot.mass, "c_true_mm": (c_true * 1000).tolist(), "sigma_l_mm": SL * 1000}
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
COL = {"x": "#1f77b4", "y": "#2ca02c", "z": "#d62728"}

# ---------------------------------------------------------------- Figure 1: identifiability / design
log("fig1 identifiability")
tilts = [0, 2, 5, 10, 15, 20]
cd_tilt = []
for th in tilts:
    P = feasible(robot, dwell_poses(th), c_true)
    inf = information_cdop(robot, P, c_true, SL, 2.0)
    ax = inf["cdop_axes"].copy()
    if th == 0: ax[2] = np.nan           # null information direction: unobservable, not zero
    cd_tilt.append(ax); summary.setdefault("fig1_schur_eigs", {})[str(th)] = inf["schur_eigs"].tolist()
cd_tilt = np.array(cd_tilt) * 1000
sig_ts = [0.5, 1, 2, 3, 5]
P15 = feasible(robot, dwell_poses(15), c_true)
cd_sig = np.array([information_cdop(robot, P15, c_true, SL, s)["cdop_axes"] for s in sig_ts]) * 1000
Ns = [10, 20, 40, 60, 90]
cd_N = []
for n in Ns:
    idx = rng.choice(len(P15), size=min(n, len(P15)), replace=False)
    cd_N.append(information_cdop(robot, P15[np.sort(idx)], c_true, SL, 2.0)["cdop_axes"])
cd_N = np.array(cd_N) * 1000
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
for j, a in enumerate("xyz"):
    axs[0].plot(tilts, cd_tilt[:, j], "o-", color=COL[a], label=f"$c_{a}$")
    axs[1].plot(sig_ts, cd_sig[:, j], "o-", color=COL[a], label=f"$c_{a}$")
    axs[2].plot(Ns, cd_N[:, j], "o-", color=COL[a], label=f"$c_{a}$")
axs[0].annotate("level only:\n$c_z$ unobservable", xy=(0, cd_tilt[1, 2]), xytext=(1, cd_tilt[1, 2] * 0.75), fontsize=8, color=COL["z"])
axs[0].set(xlabel="tilt angle [deg] (±about x and y)", ylabel="predicted CoM std [mm]", title=f"CDOP vs tilt (N={len(P15)}, $\\sigma_t$=2 N)")
axs[1].set(xlabel="tension noise $\\sigma_t$ [N]", ylabel="predicted CoM std [mm]", title="CDOP vs tension noise (15°)")
axs[2].set(xlabel="number of dwells", ylabel="predicted CoM std [mm]", title="CDOP vs dwells (15°, $\\sigma_t$=2 N)")
for ax in axs: ax.legend(fontsize=8); ax.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_identifiability.png"); plt.close(fig)
summary["fig1_cdop_vs_tilt_mm"] = {str(t): r.tolist() for t, r in zip(tilts, cd_tilt)}
summary["fig1_cdop_vs_sigma_mm"] = {str(s): r.tolist() for s, r in zip(sig_ts, cd_sig)}
summary["fig1_cdop_vs_N_mm"] = {str(n): r.tolist() for n, r in zip(Ns, cd_N)}
summary["n_dwells_15deg"] = int(len(P15))

# ---------------------------------------------------------------- Figure 2: Stage A Monte Carlo + consistency
log("fig2 stage A monte carlo")
NT_A = 300; st = 2.0
errs, nees, sds = [], [], None
for i in range(NT_A):
    d = generate(robot, P15, c_true, SL, st, rng)
    c_hat, P, _ = stage_a(robot, d["vicon"], d["t_meas"], st)
    e = c_hat - c_true; errs.append(e); nees.append(e @ np.linalg.solve(P, e)); sds = np.sqrt(np.diag(P))
errs = np.array(errs) * 1000; nees = np.array(nees)
fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
for j, a in enumerate("xyz"):
    axs[j].hist(errs[:, j], bins=25, color=COL[a], alpha=0.75)
    for s in (-1, 1): axs[j].axvline(s * sds[j] * 1000, color="k", ls="--", lw=1)
    axs[j].set(title=f"$c_{a}$ error: rms {np.sqrt(np.mean(errs[:, j]**2)):.1f} mm, pred {sds[j]*1000:.1f} mm", xlabel="error [mm]")
axs[3].hist(nees, bins=25, density=True, color="#7f7f7f", alpha=0.75, label="NEES (trials)")
xx = np.linspace(0, 15, 200); axs[3].plot(xx, chi2.pdf(xx, 3), "k-", label="$\\chi^2_3$")
axs[3].set(title=f"consistency: mean NEES {nees.mean():.2f} (expect 3)", xlabel="normalized error²"); axs[3].legend(fontsize=8)
fig.suptitle(f"Stage A (Vicon pose), {NT_A} trials, N={len(P15)} dwells at ±15°, $\\sigma_t$={st} N, $\\sigma_\\ell$=0.5 mm", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_stageA_montecarlo.png"); plt.close(fig)
summary["fig2"] = {"trials": NT_A, "rms_mm": np.sqrt(np.mean(errs**2, 0)).tolist(), "pred_sd_mm": (sds * 1000).tolist(), "mean_nees": float(nees.mean())}

# ---------------------------------------------------------------- Figure 4 (fast): loop closure vs quasi-static, and convergence
log("fig4 loop closure vs statics")
sig_list = [0.5, 1, 2, 5]
res = {"lc": [], "qs": [], "lc_o": [], "qs_o": []}
hist_lc, hist_qs = None, None
for st_ in sig_list:
    d = generate(robot, P15, c_true, SL, st_, rng)
    e_lc, e_qs, o_lc, o_qs = [], [], [], []
    for k in range(len(P15)):
        rho0 = P15[k] + np.concatenate([rng.normal(0, 0.01, 3), rng.normal(0, np.deg2rad(2), 3)])
        r1 = solve_pose(robot, rho0, d["l_meas"][k], None, c_true, SL, st_)
        r2 = solve_pose(robot, rho0, d["l_meas"][k], d["t_meas"][k], c_true, SL, st_)
        e_lc.append(np.linalg.norm(r1.rho[:3] - P15[k, :3])); e_qs.append(np.linalg.norm(r2.rho[:3] - P15[k, :3]))
        o_lc.append(np.linalg.norm(r1.rho[3:] - P15[k, 3:])); o_qs.append(np.linalg.norm(r2.rho[3:] - P15[k, 3:]))
        if st_ == 2 and k == 0: hist_lc, hist_qs = r1.history, r2.history
    res["lc"].append(np.sqrt(np.mean(np.square(e_lc))) * 1000); res["qs"].append(np.sqrt(np.mean(np.square(e_qs))) * 1000)
    res["lc_o"].append(np.rad2deg(np.sqrt(np.mean(np.square(o_lc))))); res["qs_o"].append(np.rad2deg(np.sqrt(np.mean(np.square(o_qs)))))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
axs[0].plot(sig_list, res["lc"], "s-", label="loop closure only (8 eq.)"); axs[0].plot(sig_list, res["qs"], "o-", label="loop closure + static balance (14 eq.)")
axs[0].set(xlabel="tension noise $\\sigma_t$ [N]", ylabel="position RMS error [mm]", title="pose from lengths vs lengths+tensions"); axs[0].legend(fontsize=7)
axs[1].plot(sig_list, res["lc_o"], "s-", label="loop closure only"); axs[1].plot(sig_list, res["qs_o"], "o-", label="+ static balance")
axs[1].set(xlabel="tension noise $\\sigma_t$ [N]", ylabel="orientation RMS error [deg]", title="orientation"); axs[1].legend(fontsize=7)
axs[2].semilogy(range(len(hist_lc)), hist_lc, "s-", label="loop closure only"); axs[2].semilogy(range(len(hist_qs)), hist_qs, "o-", label="+ static balance")
axs[2].set(xlabel="LM iteration", ylabel="weighted cost", title="inner-loop convergence (one dwell, 1 cm / 2° initial error)"); axs[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_loopclosure_vs_quasistatic.png"); plt.close(fig)
summary["fig4"] = {"sigma_t": sig_list, **{k: [float(v) for v in vals] for k, vals in res.items()}, "iters_lc": len(hist_lc) - 1, "iters_qs": len(hist_qs) - 1}

# ---------------------------------------------------------------- Figure 5: tension bias
log("fig5 tension bias")
NT5 = 100; st = 2.0
e_nob, e_wb, e_wbB = [], [], []
P40 = P15[np.sort(rng.choice(len(P15), 60, replace=False))]
for i in range(NT5):
    bias = rng.uniform(-2, 2, robot.n)
    d = generate(robot, P40, c_true, SL, st, rng, tension_bias=bias)
    c1, _, _ = stage_a(robot, d["vicon"], d["t_meas"], st)
    c2, P2, ex = stage_a(robot, d["vicon"], d["t_meas"], st, estimate_bias=True)
    e_nob.append(c1 - c_true); e_wb.append(c2 - c_true)
e_nob = np.array(e_nob) * 1000; e_wb = np.array(e_wb) * 1000
inf_b = stage_a(robot, P40, np.array([np.zeros(8)] * len(P40)), st, estimate_bias=True)[2]["P"]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
w = 0.35; x = np.arange(3)
axs[0].bar(x - w/2, np.sqrt(np.mean(e_nob**2, 0)), w, label="bias ignored", color="#7f7f7f")
axs[0].bar(x + w/2, np.sqrt(np.mean(e_wb**2, 0)), w, label="bias co-estimated (8 extra unknowns)", color="#1f77b4")
axs[0].set(xticks=x, xticklabels=["$c_x$", "$c_y$", "$c_z$"], ylabel="CoM RMS error [mm]", title=f"per-cable tension bias U(±2 N), {NT5} trials, N={len(P40)}"); axs[0].legend(fontsize=7)
axs[1].bar(x, np.sqrt(np.diag(inf_b)[:3]) * 1000, color="#1f77b4", label="predicted std with bias co-estimated")
axs[1].bar(x, np.sqrt(np.diag(information_cdop(robot, P40, c_true, SL, st)["P_cc"])) * 1000, 0.4, color="#2ca02c", label="predicted std, no bias unknowns")
axs[1].set(xticks=x, xticklabels=["$c_x$", "$c_y$", "$c_z$"], ylabel="predicted CoM std [mm]", title="cost of co-estimating 8 tension biases"); axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_tension_bias.png"); plt.close(fig)
summary["fig5"] = {"rms_bias_ignored_mm": np.sqrt(np.mean(e_nob**2, 0)).tolist(), "rms_bias_estimated_mm": np.sqrt(np.mean(e_wb**2, 0)).tolist(),
                   "pred_sd_with_bias_mm": (np.sqrt(np.diag(inf_b)[:3]) * 1000).tolist()}

# ---------------------------------------------------------------- Figure 3 (slow): Stage A vs Stage B vs sigma_t
log("fig3 stage A vs B (slow)")
NT_B = 30; N_B = 40
PB = P15[np.sort(rng.choice(len(P15), N_B, replace=False))]
rows = []
for st_ in sig_list:
    ea, eb, cd, pd_, od, its, perr = [], [], [], [], [], [], []
    for i in range(NT_B):
        d = generate(robot, PB, c_true, SL, st_, rng)
        ca, _, _ = stage_a(robot, d["vicon"], d["t_meas"], st_)
        rho0 = PB + np.hstack([rng.normal(0, 0.005, (N_B, 3)), rng.normal(0, np.deg2rad(1), (N_B, 3))])
        rb = stage_b(robot, rho0, d["l_meas"], d["t_meas"], SL, st_)
        ea.append(ca - c_true); eb.append(rb.com - c_true); cd.append(rb.cdop); pd_.append(rb.pdop); od.append(rb.odop); its.append(rb.iterations)
        perr.append(np.sqrt(np.mean(np.sum((rb.poses[:, :3] - PB[:, :3]) ** 2, 1))))
    ea = np.array(ea) * 1000; eb = np.array(eb) * 1000
    rows.append({"sigma_t": st_, "A_rms_mm": np.sqrt(np.mean(ea**2, 0)).tolist(), "B_rms_mm": np.sqrt(np.mean(eb**2, 0)).tolist(),
                 "B_cdop_mm": float(np.mean(cd) * 1000), "B_pdop_mm": float(np.mean(pd_) * 1000), "B_odop_deg": float(np.rad2deg(np.mean(od))),
                 "B_iters": float(np.mean(its)), "B_pose_rms_mm": float(np.mean(perr) * 1000)})
    log(f"  sigma_t={st_}: A rms {np.round(rows[-1]['A_rms_mm'],1)}  B rms {np.round(rows[-1]['B_rms_mm'],1)}  CDOP {rows[-1]['B_cdop_mm']:.1f}  iters {rows[-1]['B_iters']:.1f}")
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
for j, a in enumerate("xyz"):
    axs[j].plot(sig_list, [r["A_rms_mm"][j] for r in rows], "s--", color=COL[a], label="Stage A (Vicon pose)")
    axs[j].plot(sig_list, [r["B_rms_mm"][j] for r in rows], "o-", color=COL[a], label="Stage B (self-calibration)")
    axs[j].set(xlabel="tension noise $\\sigma_t$ [N]", ylabel="CoM RMS error [mm]", title=f"$c_{a}$"); axs[j].legend(fontsize=7); axs[j].set_ylim(bottom=0)
fig.suptitle(f"CoM error vs tension noise: N={N_B} dwells at ±15°, {NT_B} trials, $\\sigma_\\ell$=0.5 mm", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_stageA_vs_stageB.png"); plt.close(fig)
summary["fig3"] = rows

json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
log("done")
