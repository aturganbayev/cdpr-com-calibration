"""Regenerate fig2 (titles) and fig4 (loop closure vs quasi-static, redesigned)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import chi2
from model import Robot
from synth import dwell_poses, feasible, generate
from estimators import stage_a, solve_pose

OUT = "output"; robot = Robot.from_config("../SPARKY/sparky_config.json")
c_true = np.array([0.03, -0.02, 0.04]); SL = 0.0005; rng = np.random.default_rng(7)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
COL = {"x": "#1f77b4", "y": "#2ca02c", "z": "#d62728"}
P15 = feasible(robot, dwell_poses(15), c_true); fix = {}

# ---- fig2
NT_A = 300; st = 2.0; errs, nees = [], []
for i in range(NT_A):
    d = generate(robot, P15, c_true, SL, st, rng)
    c_hat, P, _ = stage_a(robot, d["vicon"], d["t_meas"], st)
    e = c_hat - c_true; errs.append(e); nees.append(e @ np.linalg.solve(P, e)); sds = np.sqrt(np.diag(P))
errs = np.array(errs) * 1000; nees = np.array(nees)
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0))
for j, a in enumerate("xyz"):
    axs[j].hist(errs[:, j], bins=25, color=COL[a], alpha=0.75)
    for s in (-1, 1): axs[j].axvline(s * sds[j] * 1000, color="k", ls="--", lw=1)
    axs[j].set_title(f"$c_{a}$: rms {np.sqrt(np.mean(errs[:, j]**2)):.1f} mm, predicted {sds[j]*1000:.1f} mm", fontsize=8.5); axs[j].set_xlabel("error [mm]")
axs[3].hist(nees, bins=25, density=True, color="#7f7f7f", alpha=0.75, label="NEES, 300 trials")
xx = np.linspace(0, 15, 200); axs[3].plot(xx, chi2.pdf(xx, 3), "k-", label="$\\chi^2_3$ density")
axs[3].set_title(f"consistency: mean NEES {nees.mean():.2f} (expected 3)", fontsize=8.5); axs[3].set_xlabel("normalized squared error"); axs[3].legend(fontsize=7)
fig.suptitle(f"Stage A (Vicon pose), {NT_A} trials, N={len(P15)} dwells at ±15°, $\\sigma_t$={st} N, $\\sigma_\\ell$=0.5 mm  (dashed: predicted ±1σ)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_stageA_montecarlo.png"); plt.close(fig)
fix["fig2"] = {"rms_mm": np.sqrt(np.mean(errs**2, 0)).tolist(), "pred_sd_mm": (sds*1000).tolist(), "mean_nees": float(nees.mean())}

# ---- fig4: loop closure vs quasi-static pose estimation
sl_list = [0.5, 1, 2, 5, 10]; st_ = 1.0; NT = 3
res = {k: [] for k in ["lc", "qs", "qs0", "lc_o", "qs_o", "qs0_o"]}
for sl in sl_list:
    acc = {k: [] for k in res}
    for trial in range(NT):
        d = generate(robot, P15, c_true, sl / 1000, st_, rng)
        for k in range(len(P15)):
            rho0 = P15[k] + np.concatenate([rng.normal(0, 0.01, 3), rng.normal(0, np.deg2rad(2), 3)])
            r_lc = solve_pose(robot, rho0, d["l_meas"][k], None, c_true, sl / 1000, st_)
            r_qs = solve_pose(robot, rho0, d["l_meas"][k], d["t_meas"][k], c_true, sl / 1000, st_)
            r_q0 = solve_pose(robot, rho0, d["l_meas"][k], d["t_meas"][k], np.zeros(3), sl / 1000, st_)   # wrong CoM assumed
            for key, r in (("lc", r_lc), ("qs", r_qs), ("qs0", r_q0)):
                acc[key].append(np.linalg.norm(r.rho[:3] - P15[k, :3])); acc[key + "_o"].append(np.linalg.norm(r.rho[3:] - P15[k, 3:]))
    for key in res: res[key].append(np.sqrt(np.mean(np.square(acc[key]))))
pos = {k: np.array(v) * 1000 for k, v in res.items() if not k.endswith("_o")}; ori = {k: np.rad2deg(np.array(v)) for k, v in res.items() if k.endswith("_o")}
d2 = generate(robot, P15, c_true, SL, 2.0, rng); rho0 = P15[0] + np.array([0.01, -0.01, 0.01, np.deg2rad(2), np.deg2rad(-2), np.deg2rad(2)])
h_lc = solve_pose(robot, rho0, d2["l_meas"][0], None, c_true, SL, 2.0).history; h_qs = solve_pose(robot, rho0, d2["l_meas"][0], d2["t_meas"][0], c_true, SL, 2.0).history
fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.1))
axs[0].plot(sl_list, pos["lc"], "s-", label="loop closure only (8 eq.)"); axs[0].plot(sl_list, pos["qs"], "o-", label="+ static balance, true CoM (14 eq.)"); axs[0].plot(sl_list, pos["qs0"], "^--", color="#d62728", label="+ static balance, CoM assumed 0")
axs[0].set(xlabel="cable-length noise $\\sigma_\\ell$ [mm]", ylabel="position RMS error [mm]", title=f"position ($\\sigma_t$={st_} N, N={len(P15)}, {NT} trials)"); axs[0].legend(fontsize=7)
axs[1].plot(sl_list, ori["lc_o"], "s-", label="loop closure only"); axs[1].plot(sl_list, ori["qs_o"], "o-", label="+ static balance, true CoM"); axs[1].plot(sl_list, ori["qs0_o"], "^--", color="#d62728", label="+ static balance, CoM assumed 0")
axs[1].set(xlabel="cable-length noise $\\sigma_\\ell$ [mm]", ylabel="orientation RMS error [deg]", title="orientation"); axs[1].legend(fontsize=7)
axs[2].semilogy(range(len(h_lc)), h_lc, "s-", label="loop closure only"); axs[2].semilogy(range(len(h_qs)), h_qs, "o-", label="+ static balance")
axs[2].set(xlabel="Levenberg–Marquardt iteration", ylabel="weighted cost", title="inner-loop convergence (1 cm / 2° initial error)"); axs[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_loopclosure_vs_quasistatic.png"); plt.close(fig)
fix["fig4"] = {"sigma_l_mm": sl_list, "sigma_t": st_, "pos_mm": {k: v.tolist() for k, v in pos.items()}, "ori_deg": {k: v.tolist() for k, v in ori.items()}, "iters": [len(h_lc)-1, len(h_qs)-1]}
json.dump(fix, open(f"{OUT}/summary_fix.json", "w"), indent=1); print(json.dumps(fix["fig4"], indent=0)[:900]); print("fig2:", fix["fig2"])
