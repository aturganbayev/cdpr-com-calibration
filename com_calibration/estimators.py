"""Center-of-mass estimators for the static eight-cable platform.

Stage A : pose known (Vicon)            -> linear weighted least squares for c.
Stage B : pose unknown (self-calibration) -> joint Gauss-Newton / Levenberg-Marquardt over
          x = [c ; rho_1 ... rho_N] with loop-closure (8/pose) and static-balance (6/pose) residuals.
FK      : per-pose pose estimate from loop closure only, or loop closure + static balance (c fixed).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from model import Robot, lengths, moment_arms, platform_gravity, skew, static_residual, structure_matrix, rotation


# ----------------------------------------------------------------------------- Stage A
def stage_a(robot: Robot, poses: np.ndarray, tensions: np.ndarray, sigma_t: float,
            estimate_bias: bool = False):
    """Linear WLS for the CoM from known poses and measured tensions.

    Returns (c_hat, P_cc, extra) where extra holds the per-pose force-balance check and,
    if estimate_bias, the estimated per-cable tension biases.
    """
    n_par = 3 + (robot.n if estimate_bias else 0)
    N_mat = np.zeros((n_par, n_par)); b_vec = np.zeros(n_par)
    force_check = []
    for rho, t in zip(poses, tensions):
        M = moment_arms(robot, rho)                   # (8,3): moment per unit tension, platform frame
        z = M.T @ t                                   # measured moment
        H = np.zeros((3, n_par))
        H[:, :3] = robot.mass * skew(platform_gravity(rho))
        if estimate_bias:
            H[:, 3:] = -M.T                           # z = m[g]x c + M^T b  ->  move bias to unknowns
        Q = sigma_t ** 2 * (M.T @ M)                  # covariance of z from tension noise
        Qi = np.linalg.inv(Q)
        N_mat += H.T @ Qi @ H; b_vec += H.T @ Qi @ z
        R = rotation(rho)
        f = R.T @ (structure_matrix(robot, rho)[:3] @ t) + robot.mass * platform_gravity(rho)
        force_check.append(np.linalg.norm(f))
    P = np.linalg.pinv(N_mat)
    x = P @ b_vec
    return x[:3], P[:3, :3], {"force_residual_N": np.array(force_check), "bias": x[3:] if estimate_bias else None, "P": P}


# ----------------------------------------------------------------------------- residual blocks
def pose_residual(robot: Robot, rho: np.ndarray, l_meas: np.ndarray, t_meas: np.ndarray | None,
                  com: np.ndarray, sigma_l: float, sigma_t: float) -> np.ndarray:
    """Whitened residual for one dwell: 8 loop-closure rows, plus 6 static rows if tensions given."""
    r = [(l_meas - lengths(robot, rho)) / sigma_l]
    if t_meas is not None:
        R = rotation(rho)
        A = structure_matrix(robot, rho)
        B = np.vstack([R.T @ A[:3], R.T @ A[3:]])    # residual = B t - required ; noise cov = s_t^2 B B^T
        S = sigma_t ** 2 * (B @ B.T) + 1e-12 * np.eye(6)
        L = np.linalg.cholesky(S)
        r.append(np.linalg.solve(L, static_residual(robot, rho, t_meas, com)))
    return np.concatenate(r)


def block_jacobian(fun, x0: np.ndarray, eps: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Forward-difference Jacobian of fun at x0. Returns (f0, J)."""
    f0 = fun(x0)
    J = np.empty((f0.size, x0.size))
    for j in range(x0.size):
        x = x0.copy(); x[j] += eps
        J[:, j] = (fun(x) - f0) / eps
    return f0, J


# ----------------------------------------------------------------------------- inner-loop FK
@dataclass
class FKResult:
    rho: np.ndarray
    P: np.ndarray
    iterations: int
    history: list = field(default_factory=list)


def solve_pose(robot: Robot, rho0: np.ndarray, l_meas: np.ndarray, t_meas: np.ndarray | None,
               com: np.ndarray, sigma_l: float, sigma_t: float, max_iter: int = 20, tol: float = 1e-10,
               damping: float = 1e-3) -> FKResult:
    """Levenberg-Marquardt pose estimate from loop closure (t_meas=None) or loop closure + statics."""
    fun = lambda rho: pose_residual(robot, rho, l_meas, t_meas, com, sigma_l, sigma_t)
    rho = rho0.copy(); lam = damping; hist = []
    f, J = block_jacobian(fun, rho)
    cost = f @ f; hist.append(cost)
    for it in range(1, max_iter + 1):
        Nmat = J.T @ J
        step = np.linalg.solve(Nmat + lam * np.diag(np.diag(Nmat)), -J.T @ f)
        rho_new = rho + step
        f_new = fun(rho_new); cost_new = f_new @ f_new
        if cost_new < cost:
            rho, f, cost = rho_new, f_new, cost_new; lam = max(lam / 10, 1e-9)
            f, J = block_jacobian(fun, rho)
            hist.append(cost)
            if np.linalg.norm(step) < tol:
                break
        else:
            lam *= 10; hist.append(cost)
    P = np.linalg.pinv(J.T @ J)
    return FKResult(rho, P, it, hist)


# ----------------------------------------------------------------------------- Stage B
@dataclass
class StageBResult:
    com: np.ndarray
    poses: np.ndarray
    P_cc: np.ndarray
    pdop: float
    odop: float
    cdop: float
    iterations: int
    history: list
    bias: np.ndarray | None = None


def stage_b(robot: Robot, poses0: np.ndarray, l_meas: np.ndarray, t_meas: np.ndarray,
            sigma_l: float, sigma_t: float, com0: np.ndarray | None = None,
            estimate_bias: bool = False, max_iter: int = 30, tol: float = 1e-9) -> StageBResult:
    """Joint estimate of the CoM (and optional per-cable tension biases) and all N poses.

    Gauss-Newton with Levenberg-Marquardt damping on the dense normal equations, assembled from
    per-pose blocks (each block depends only on its own pose and on the shared parameters).
    """
    N = len(poses0); nb = robot.n if estimate_bias else 0; npar = 3 + nb
    x = np.concatenate([np.zeros(3) if com0 is None else com0, np.zeros(nb), poses0.ravel()])

    def blocks(x):
        out = []
        for k in range(N):
            rho = x[npar + 6 * k: npar + 6 * k + 6]
            def fk(v, k=k):
                cc = v[:3]; bb = v[3:npar] if nb else np.zeros(robot.n); rr = v[npar:]
                return pose_residual(robot, rr, l_meas[k], t_meas[k] - bb, cc, sigma_l, sigma_t)
            v = np.concatenate([x[:npar], rho])
            f, J = block_jacobian(fk, v)
            out.append((f, J[:, :npar], J[:, npar:]))
        return out

    def assemble(bl):
        n = npar + 6 * N
        Nmat = np.zeros((n, n)); g = np.zeros(n); cost = 0.0
        for k, (f, Jp, Jr) in enumerate(bl):
            s = slice(npar + 6 * k, npar + 6 * k + 6)
            Nmat[:npar, :npar] += Jp.T @ Jp; Nmat[:npar, s] += Jp.T @ Jr; Nmat[s, :npar] += Jr.T @ Jp; Nmat[s, s] += Jr.T @ Jr
            g[:npar] += Jp.T @ f; g[s] += Jr.T @ f; cost += f @ f
        return Nmat, g, cost

    lam = 1e-3; hist = []
    bl = blocks(x); Nmat, g, cost = assemble(bl); hist.append(cost)
    for it in range(1, max_iter + 1):
        step = np.linalg.solve(Nmat + lam * np.diag(np.diag(Nmat)), -g)
        x_new = x + step
        bl_new = blocks(x_new); Nmat_new, g_new, cost_new = assemble(bl_new)
        if cost_new < cost:
            x, bl, Nmat, g, cost = x_new, bl_new, Nmat_new, g_new, cost_new
            lam = max(lam / 10, 1e-9); hist.append(cost)
            if np.linalg.norm(step) < tol:
                break
        else:
            lam *= 10; hist.append(cost)
    P = np.linalg.pinv(Nmat)
    pos_var = [np.trace(P[npar + 6 * k: npar + 6 * k + 3, npar + 6 * k: npar + 6 * k + 3]) for k in range(N)]
    ori_var = [np.trace(P[npar + 6 * k + 3: npar + 6 * k + 6, npar + 6 * k + 3: npar + 6 * k + 6]) for k in range(N)]
    return StageBResult(x[:3], x[npar:].reshape(N, 6), P[:3, :3],
                        float(np.sqrt(np.mean(pos_var))), float(np.sqrt(np.mean(ori_var))),
                        float(np.sqrt(np.trace(P[:3, :3]))), it, hist,
                        bias=(x[3:3 + nb] if nb else None))


def information_cdop(robot: Robot, poses: np.ndarray, com: np.ndarray, sigma_l: float, sigma_t: float):
    """Predicted CoM covariance (and PDOP/ODOP) at the true solution, without noise: the design metric."""
    N = len(poses); npar = 3; n = npar + 6 * N
    Nmat = np.zeros((n, n))
    for k, rho in enumerate(poses):
        t = None  # tensions only enter through the residual value, not its Jacobian at the truth; use any feasible t
        from model import tension_distribution
        t = tension_distribution(robot, rho, com)
        def fk(v):
            return pose_residual(robot, v[3:], lengths(robot, rho), t, v[:3], sigma_l, sigma_t)
        _, J = block_jacobian(fk, np.concatenate([com, rho]))
        Jp, Jr = J[:, :3], J[:, 3:]
        s = slice(npar + 6 * k, npar + 6 * k + 6)
        Nmat[:3, :3] += Jp.T @ Jp; Nmat[:3, s] += Jp.T @ Jr; Nmat[s, :3] += Jr.T @ Jp; Nmat[s, s] += Jr.T @ Jr
    w = np.linalg.eigvalsh(Nmat[:3, :3] - Nmat[:3, 3:] @ np.linalg.pinv(Nmat[3:, 3:]) @ Nmat[3:, :3])
    P = np.linalg.pinv(Nmat)
    Pcc = P[:3, :3]
    return {"P_cc": Pcc, "cdop_axes": np.sqrt(np.clip(np.diag(Pcc), 0, None)), "schur_eigs": w,
            "pdop": float(np.sqrt(np.mean([np.trace(P[3 + 6 * k: 6 + 6 * k, 3 + 6 * k: 6 + 6 * k]) for k in range(N)]))),
            "odop": float(np.sqrt(np.mean([np.trace(P[6 + 6 * k: 9 + 6 * k, 6 + 6 * k: 9 + 6 * k]) for k in range(N)])))}
