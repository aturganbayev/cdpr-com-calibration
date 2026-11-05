"""When do static-balance rows help the pose? Orientation error vs length noise for several tension qualities."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from model import Robot
from synth import dwell_poses, feasible, generate
from estimators import solve_pose
robot = Robot.from_config("../SPARKY/sparky_config.json"); c_true = np.array([0.03, -0.02, 0.04]); rng = np.random.default_rng(11)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
P = feasible(robot, dwell_poses(15), c_true)[::3]          # 30 dwells
sl_list = [0.5, 2, 5, 10]; st_list = [1.0, 0.1, 0.02]; out = {}
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.1))
for st in st_list:
    pos, ori = [], []
    for sl in sl_list:
        d = generate(robot, P, c_true, sl / 1000, st, rng); e_lc, e_qs, o_lc, o_qs = [], [], [], []
        for k in range(len(P)):
            rho0 = P[k] + np.concatenate([rng.normal(0, 0.01, 3), rng.normal(0, np.deg2rad(2), 3)])
            r1 = solve_pose(robot, rho0, d["l_meas"][k], None, c_true, sl / 1000, st)
            r2 = solve_pose(robot, rho0, d["l_meas"][k], d["t_meas"][k], c_true, sl / 1000, st)
            e_lc.append(np.linalg.norm(r1.rho[:3] - P[k, :3])); e_qs.append(np.linalg.norm(r2.rho[:3] - P[k, :3]))
            o_lc.append(np.linalg.norm(r1.rho[3:] - P[k, 3:])); o_qs.append(np.linalg.norm(r2.rho[3:] - P[k, 3:]))
        pos.append((np.sqrt(np.mean(np.square(e_lc))) * 1000, np.sqrt(np.mean(np.square(e_qs))) * 1000))
        ori.append((np.rad2deg(np.sqrt(np.mean(np.square(o_lc)))), np.rad2deg(np.sqrt(np.mean(np.square(o_qs))))))
    pos, ori = np.array(pos), np.array(ori); out[str(st)] = {"pos": pos.tolist(), "ori": ori.tolist()}
    axs[0].plot(sl_list, pos[:, 1], "o-", label=f"+ statics, $\\sigma_t$={st} N"); axs[1].plot(sl_list, ori[:, 1], "o-", label=f"+ statics, $\\sigma_t$={st} N")
axs[0].plot(sl_list, pos[:, 0], "k--", label="loop closure only"); axs[1].plot(sl_list, ori[:, 0], "k--", label="loop closure only")
axs[0].set(xlabel="cable-length noise $\\sigma_\\ell$ [mm]", ylabel="position RMS error [mm]", title="position: statics help only with load-cell tensions"); axs[0].legend(fontsize=7)
axs[1].set(xlabel="cable-length noise $\\sigma_\\ell$ [mm]", ylabel="orientation RMS error [deg]", title="orientation"); axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("output/fig4b_statics_help_pose.png"); plt.close(fig)
json.dump(out, open("output/summary_fig4b.json", "w"), indent=1); print(json.dumps(out))
