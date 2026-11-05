"""Sanity checks for the static model signs."""
import numpy as np
from model import Robot, tension_distribution, static_residual, gravity_wrench, structure_matrix, moment_arms, platform_gravity, skew, G

robot = Robot.from_config("../SPARKY/sparky_config.json")
rho = np.array([0.3, 0.1, 1.0, 0.0, 0.0, 0.0])
print(f"mass {robot.mass} kg, weight {robot.mass*G:.2f} N, t bounds [{robot.t_min}, {robot.t_max}] N")

# 1. zero CoM: tensions balance weight, no net moment
t0 = tension_distribution(robot, rho, np.zeros(3))
print("c=0 tensions [N]:", np.round(t0, 2), " residual:", np.abs(static_residual(robot, rho, t0, np.zeros(3))).max())

# 2. CoM shifted +5 cm in x: cables attached on the +x side must carry more load
c = np.array([0.05, 0.0, 0.0])
t1 = tension_distribution(robot, rho, c)
xs = np.sign(robot.attachments[:, 0])
up = np.sum((t1 - t0) * (robot.attachments[:, 0] > 0)) ; dn = np.sum((t1 - t0) * (robot.attachments[:, 0] < 0))
print("c=+5cm x: dT on +x attachments %.2f N, on -x attachments %.2f N (expect +/-)" % (up, dn))
print("   residual with true c:", np.abs(static_residual(robot, rho, t1, c)).max(),
      " residual with c=0:", np.abs(static_residual(robot, rho, t1, np.zeros(3))).max())

# 3. Stage-A linear relation: sum_i m_i t_i == m [g_p]x c   (level pose)
M = moment_arms(robot, rho)
z = M.T @ t1
H = robot.mass * skew(platform_gravity(rho))
print("moment from tensions:", np.round(z, 4), " m[g_p]x c:", np.round(H @ c, 4))
print("rank of m[g_p]x at level pose:", np.linalg.matrix_rank(H), "(expect 2; c_z invisible)")

# 4. tilt 15 deg about y: c_z becomes visible
c2 = np.array([0.05, -0.02, 0.08])
rho_t = np.array([0.3, 0.1, 1.0, 0.0, np.deg2rad(15), 0.0])
t2 = tension_distribution(robot, rho_t, c2)
z2 = moment_arms(robot, rho_t).T @ t2
H2 = robot.mass * skew(platform_gravity(rho_t))
c_ls = np.linalg.lstsq(H2, z2, rcond=None)[0]
print("tilted: recovered c from one pose (ill-posed, min-norm):", np.round(c_ls, 4), " true:", c2)
# two tilted poses (about x and about y) -> full rank
rho_x = np.array([0.3, 0.1, 1.0, np.deg2rad(15), 0.0, 0.0])
t3 = tension_distribution(robot, rho_x, c2)
Hs = np.vstack([H2, robot.mass * skew(platform_gravity(rho_x))]); zs = np.concatenate([z2, moment_arms(robot, rho_x).T @ t3])
print("two tilted poses: rank", np.linalg.matrix_rank(Hs), " recovered c:", np.round(np.linalg.lstsq(Hs, zs, rcond=None)[0], 6))
