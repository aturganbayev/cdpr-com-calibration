"""Synthetic calibration data: dwell pose sets and noisy measurements for a known CoM."""
from __future__ import annotations

import numpy as np

from model import Robot, lengths, tension_distribution


def dwell_poses(tilt_deg: float, positions: np.ndarray | None = None, include_level: bool = True,
                axes: str = "xy") -> np.ndarray:
    """Grid of positions, each visited level and tilted +/- tilt about x and about y."""
    if positions is None:
        xs, ys, zs = [0.0, 0.25, 0.5], [0.0, 0.25], [0.6, 0.9, 1.2]
        positions = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    t = np.deg2rad(tilt_deg)
    att = []
    if include_level or tilt_deg == 0:
        att.append([0, 0, 0])
    if tilt_deg > 0:
        if "x" in axes: att += [[t, 0, 0], [-t, 0, 0]]
        if "y" in axes: att += [[0, t, 0], [0, -t, 0]]
    return np.array([np.concatenate([p, a]) for p in positions for a in att])


def feasible(robot: Robot, poses: np.ndarray, com: np.ndarray) -> np.ndarray:
    keep = []
    for rho in poses:
        try:
            tension_distribution(robot, rho, com); keep.append(True)
        except RuntimeError:
            keep.append(False)
    return poses[np.array(keep)]


def generate(robot: Robot, poses: np.ndarray, com: np.ndarray, sigma_l: float, sigma_t: float,
             rng: np.random.Generator, tension_bias: np.ndarray | None = None,
             tension_scale: float = 1.0, sigma_pose=(0.0005, np.deg2rad(0.1))):
    """True tensions/lengths at each dwell plus noisy measurements and a noisy 'Vicon' pose."""
    T = np.array([tension_distribution(robot, rho, com) for rho in poses])
    L = np.array([lengths(robot, rho) for rho in poses])
    t_meas = tension_scale * T + rng.normal(0, sigma_t, T.shape)
    if tension_bias is not None:
        t_meas = t_meas + tension_bias
    l_meas = L + rng.normal(0, sigma_l, L.shape)
    vicon = poses + np.hstack([rng.normal(0, sigma_pose[0], (len(poses), 3)), rng.normal(0, sigma_pose[1], (len(poses), 3))])
    return {"T": T, "L": L, "t_meas": t_meas, "l_meas": l_meas, "vicon": vicon}
