"""Replot fig3 from saved numbers and regenerate fig2 (same seed as fix_figs) without 'Stage' labels."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import chi2
from model import Robot
from synth import dwell_poses, feasible, generate
from estimators import stage_a
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
COL = {"x": "#1f77b4", "y": "#2ca02c", "z": "#d62728"}
s = json.load(open("output/summary.json")); rows = s["fig3"]; sig = [r["sigma_t"] for r in rows]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
for j, a in enumerate("xyz"):
    axs[j].plot(sig, [r["A_rms_mm"][j] for r in rows], "s--", color=COL[a], label="pose given (Vicon)")
    axs[j].plot(sig, [r["B_rms_mm"][j] for r in rows], "o-", color=COL[a], label="pose and CoM estimated jointly")
    axs[j].set(xlabel="tension noise $\\sigma_t$ [N]", ylabel="CoM RMS error [mm]", title=f"$c_{a}$"); axs[j].legend(fontsize=7); axs[j].set_ylim(bottom=0)
fig.suptitle("CoM error vs tension noise: 40 dwells at ±15°, 30 trials, $\\sigma_\\ell$=0.5 mm", fontsize=9)
fig.tight_layout(); fig.savefig("output/fig3_stageA_vs_stageB.png"); plt.close(fig)
robot = Robot.from_config("../SPARKY/sparky_config.json"); c_true = np.array([0.03, -0.02, 0.04]); SL = 0.0005; rng = np.random.default_rng(7)
P15 = feasible(robot, dwell_poses(15), c_true); NT_A = 300; st = 2.0; errs, nees = [], []
for i in range(NT_A):
    d = generate(robot, P15, c_true, SL, st, rng); c_hat, P, _ = stage_a(robot, d["vicon"], d["t_meas"], st)
    e = c_hat - c_true; errs.append(e); nees.append(e @ np.linalg.solve(P, e)); sds = np.sqrt(np.diag(P))
errs = np.array(errs) * 1000; nees = np.array(nees)
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0))
for j, a in enumerate("xyz"):
    axs[j].hist(errs[:, j], bins=25, color=COL[a], alpha=0.75)
    for k in (-1, 1): axs[j].axvline(k * sds[j] * 1000, color="k", ls="--", lw=1)
    axs[j].set_title(f"$c_{a}$: rms {np.sqrt(np.mean(errs[:, j]**2)):.1f} mm, predicted {sds[j]*1000:.1f} mm", fontsize=8.5); axs[j].set_xlabel("error [mm]")
axs[3].hist(nees, bins=25, density=True, color="#7f7f7f", alpha=0.75, label="normalized error, 300 trials")
xx = np.linspace(0, 15, 200); axs[3].plot(xx, chi2.pdf(xx, 3), "k-", label="$\\chi^2_3$ density")
axs[3].set_title(f"consistency: mean {nees.mean():.2f} (expected 3)", fontsize=8.5); axs[3].set_xlabel("normalized squared error"); axs[3].legend(fontsize=7)
fig.suptitle(f"{NT_A} trials, {len(P15)} dwells at ±15°, $\\sigma_t$={st} N, $\\sigma_\\ell$=0.5 mm (dashed: predicted ±1σ)", fontsize=9)
fig.tight_layout(); fig.savefig("output/fig2_stageA_montecarlo.png"); plt.close(fig)
print("fig2 rms", np.round(np.sqrt(np.mean(errs**2, 0)), 1), "pred", np.round(sds*1000, 1), "nees", round(nees.mean(), 2))
