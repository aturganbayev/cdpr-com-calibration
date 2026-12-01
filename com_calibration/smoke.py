"""One end-to-end run of both estimators on synthetic data."""
import time, numpy as np
from model import Robot
from synth import dwell_poses, feasible, generate
from estimators import stage_a, stage_b, solve_pose, information_cdop

robot = Robot.from_config("../SPARKY/sparky_config.json")
c_true = np.array([0.03, -0.02, 0.04]); rng = np.random.default_rng(1)
sl, st = 0.0005, 2.0
poses = feasible(robot, dwell_poses(15), c_true); print("dwells:", len(poses))
d = generate(robot, poses, c_true, sl, st, rng)
c_a, P_a, ex = stage_a(robot, d["vicon"], d["t_meas"], st)
print("Stage A: c_hat", np.round(c_a*1000,1), "mm  pred sd", np.round(np.sqrt(np.diag(P_a))*1000,1), "mm  err", np.round((c_a-c_true)*1000,1))
t0 = time.time()
rho0 = poses + np.hstack([rng.normal(0, 0.005, (len(poses),3)), rng.normal(0, np.deg2rad(1), (len(poses),3))])
rb = stage_b(robot, rho0, d["l_meas"], d["t_meas"], sl, st)
print(f"Stage B ({time.time()-t0:.1f}s, {rb.iterations} it): c_hat", np.round(rb.com*1000,1), "mm  CDOP", round(rb.cdop*1000,1), "mm  PDOP", round(rb.pdop*1000,2), "mm  ODOP", round(np.rad2deg(rb.odop),3), "deg")
print("   pose RMS err vs truth: %.2f mm" % (np.sqrt(np.mean(np.sum((rb.poses[:, :3]-poses[:, :3])**2, 1)))*1000))
# loop closure only vs with statics, one pose
k = 0
r1 = solve_pose(robot, rho0[k], d["l_meas"][k], None, c_true, sl, st)
r2 = solve_pose(robot, rho0[k], d["l_meas"][k], d["t_meas"][k], c_true, sl, st)
print("FK loop-closure only: err %.2f mm, %d it; with statics: err %.2f mm, %d it" % (np.linalg.norm(r1.rho[:3]-poses[k,:3])*1000, r1.iterations, np.linalg.norm(r2.rho[:3]-poses[k,:3])*1000, r2.iterations))
info = information_cdop(robot, poses, c_true, sl, st); print("design CDOP axes [mm]:", np.round(info["cdop_axes"]*1000,1))
lvl = feasible(robot, dwell_poses(0), c_true); info0 = information_cdop(robot, lvl, c_true, sl, st); print("level-only CDOP axes [mm]:", np.round(info0["cdop_axes"]*1000,1), " Schur eigs:", info0["schur_eigs"])
