"""Static model of the SPARKY eight-cable suspended platform with an unknown center of mass.

Conventions (match SPARC-SIM): anchors a_i in the world frame, attachments b_i in the platform
frame, cable vector l_i = a_i - r - R b_i (attachment -> anchor), structure matrix rows
[u_i ; (R b_i) x u_i] with moments about the platform origin in world axes.
Pose rho = [x, y, z, roll, pitch, yaw], XYZ Euler angles in radians.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

G = 9.81


def load_robot_config(path: str) -> dict:
    """Read a flat or sectioned SPARKY config (mirrors SPARC-SIM's helpers/robot_config.py, Oct 21 2026):
    the `critical_for_trajectory` block, if present, is merged into the top level."""
    cfg = json.load(open(path))
    if "critical_for_trajectory" in cfg:
        cfg = {**cfg, **cfg.pop("critical_for_trajectory")}
    return cfg


def config_hash(path: str) -> str:
    """SHA-256 of the exact file bytes (the lab's trajectory-registry convention)."""
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@dataclass
class Robot:
    anchors: np.ndarray        # (8, 3) world frame
    attachments: np.ndarray    # (8, 3) platform frame
    mass: float
    t_min: float
    t_max: float
    name: str = "robot"

    @classmethod
    def from_config(cls, path: str, attachment_key: str = "attachment_points") -> "Robot":
        cfg = load_robot_config(path)
        conn = cfg["cable_connections"]
        anchors = np.array([cfg["stands"][c["stand"]] for c in conn], float)
        attachments = np.array([cfg[attachment_key][c["attachment_point"]] for c in conn], float)
        return cls(anchors, attachments, float(cfg["payload_mass"]),
                   float(cfg.get("cable_min_tension", 2.0)), float(cfg.get("cable_max_tension", 100.0)),
                   name=path)

    @property
    def n(self) -> int:
        return len(self.anchors)


def rotation(rho: np.ndarray) -> np.ndarray:
    return Rotation.from_euler("xyz", rho[3:6]).as_matrix()


def cables(robot: Robot, rho: np.ndarray):
    """Return cable vectors (8,3), lengths (8,), unit vectors (8,3), rotated attachments R b_i (8,3)."""
    R = rotation(rho)
    rb = robot.attachments @ R.T
    l = robot.anchors - rho[:3] - rb
    lengths = np.linalg.norm(l, axis=1)
    return l, lengths, l / lengths[:, None], rb


def lengths(robot: Robot, rho: np.ndarray) -> np.ndarray:
    return cables(robot, rho)[1]


def structure_matrix(robot: Robot, rho: np.ndarray) -> np.ndarray:
    """A (6x8) such that A t is the cable wrench [force; moment about platform origin] in world axes."""
    _, _, u, rb = cables(robot, rho)
    return np.vstack([u.T, np.cross(rb, u).T])


def gravity_wrench(robot: Robot, rho: np.ndarray, com: np.ndarray) -> np.ndarray:
    """Wrench the cables must supply at rest, world axes: [m g z ; (R c) x (m g z)]."""
    R = rotation(rho)
    f = np.array([0.0, 0.0, robot.mass * G])
    return np.concatenate([f, np.cross(R @ com, f)])


def platform_gravity(rho: np.ndarray) -> np.ndarray:
    """Gravity vector expressed in the platform frame, g_p = R^T [0,0,-g]."""
    return rotation(rho).T @ np.array([0.0, 0.0, -G])


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def tension_distribution(robot: Robot, rho: np.ndarray, com: np.ndarray,
                         t_ref: float | None = None) -> np.ndarray:
    """Feasible static tensions: A t = w_g, t_min <= t <= t_max, closest to t_ref (2-norm).

    Mimics a model-based controller resolving the two degrees of redundancy. Any feasible
    distribution satisfies equilibrium; the estimator does not depend on which one is chosen.
    """
    A = structure_matrix(robot, rho)
    w = gravity_wrench(robot, rho, com)
    t_ref = 0.5 * (robot.t_min + robot.t_max) if t_ref is None else t_ref
    t0 = np.linalg.lstsq(A, w, rcond=None)[0]
    res = minimize(lambda t: np.sum((t - t_ref) ** 2), np.clip(t0, robot.t_min, robot.t_max),
                   jac=lambda t: 2 * (t - t_ref), method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda t: A @ t - w, "jac": lambda t: A}],
                   bounds=[(robot.t_min, robot.t_max)] * robot.n,
                   options={"ftol": 1e-12, "maxiter": 200})
    if not res.success or np.max(np.abs(A @ res.x - w)) > 1e-6:
        raise RuntimeError(f"infeasible tension distribution at rho={rho}: {res.message}")
    return res.x


def static_residual(robot: Robot, rho: np.ndarray, t: np.ndarray, com: np.ndarray) -> np.ndarray:
    """Six static-balance residuals in the platform frame: cable wrench + m g_p, moment - m [g_p]x c."""
    R = rotation(rho)
    A = structure_matrix(robot, rho)
    w = A @ t
    gp = platform_gravity(rho)
    f_res = R.T @ w[:3] + robot.mass * gp
    m_res = R.T @ w[3:] - robot.mass * skew(gp) @ com
    return np.concatenate([f_res, m_res])


def moment_arms(robot: Robot, rho: np.ndarray) -> np.ndarray:
    """m_i = R^T ((R b_i) x u_i): moment per unit tension of cable i, platform frame. Shape (8,3)."""
    R = rotation(rho)
    _, _, u, rb = cables(robot, rho)
    return np.cross(rb, u) @ R
