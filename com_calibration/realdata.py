"""Loaders and dwell extraction for the November 2025 robot and Vicon logs."""
from __future__ import annotations

import glob, os, re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import warnings
import scipy.io as sio
warnings.filterwarnings('ignore', module='scipy.io.matlab')
from scipy.spatial.transform import Rotation

DRIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "google_drive", "Experiments ", "SPRAC Self Calibration w- Filippo")
FS_CDPR, FS_VICON = 500.0, 100.0                            # Hz
CUBE = np.array([331.0, 331.0, 354.0])                     # mm
R_M_PM = (CUBE * [1, 1, -1] / 2 + [-12.7, -12.7, -(5 + 3.65)]) / 1000.0   # marker -> platform centre, marker frame, m

COLS = ([f"len_{i}" for i in range(1, 9)] + [f"ten_{i}" for i in range(1, 9)] + [f"tenf_{i}" for i in range(1, 9)]
        + [f"offt_{i}" for i in range(1, 9)] + [f"offm_{i}" for i in range(1, 9)] + [f"stat_{i}" for i in range(1, 9)] + ["stopped"])   # 49 columns; the log header fuses the last two names


def geometry(npts: int = 10):
    """Anchors (8,3) and attachments (8,3) for the November 2025 runs."""
    m = sio.loadmat(os.path.join(DRIVE, "planned trajectory (pose, len, ten, wrench)", f"{npts}pt_3sec_minsnappolytraj_loop.mat"), squeeze_me=True)
    return np.array(m["anch_pts"], float), np.array(m["attch_pts"], float)


def waypoints(npts: int) -> np.ndarray:
    w = np.loadtxt(os.path.join(DRIVE, "desired waypoints", f"8_cable_ARDC_shortpath_{npts}_LENGTH.csv"), delimiter=",")
    return w.T  # (npts, 6): x y z r p y


def list_runs():
    out = []
    for f in sorted(glob.glob(os.path.join(DRIVE, "cdprLog (len, ten, filt ten)", "*_cdprLog.csv"))):
        tag = os.path.basename(f).replace("_cdprLog.csv", "")
        v = os.path.join(DRIVE, "viconLog (untransformed pose)", tag + "_viconLog.csv")
        if os.path.exists(v):
            out.append((tag, int(re.match(r"(\d+)pt", tag).group(1)), f, v))
    return out


def load_cdpr_log(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, skiprows=1, names=COLS, low_memory=False)
    df["t"] = np.arange(len(df)) / FS_CDPR
    return df


@dataclass
class Dwell:
    k: int
    t0: float; t1: float
    lengths: np.ndarray; ten_raw: np.ndarray; ten_filt: np.ndarray; ten_std: np.ndarray
    nominal: bool
    dldt_pre: np.ndarray | None = None   # m/s over the 1 s before the stop, + = paying out
    pos: np.ndarray | None = None      # platform centre in CDPR frame, m (Vicon)
    rot: np.ndarray | None = None      # platform rotation matrix (Vicon)
    pos_std: np.ndarray | None = None
    planned: np.ndarray | None = None  # planned waypoint position


def cdpr_dwells(df: pd.DataFrame, tail_s: float = 1.5, min_s: float = 1.0) -> list[Dwell]:
    s = df["stopped"].to_numpy().astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], s, [0]])))
    starts, ends = edges[0::2], edges[1::2]
    out = []
    for k, (a, b) in enumerate(zip(starts, ends)):
        if (b - a) / FS_CDPR < min_s:
            continue
        seg = df.iloc[max(a, b - int(tail_s * FS_CDPR)):b]
        stat_ok = all((seg[f"stat_{i}"].astype(str) == "d237").all() for i in range(1, 9))
        pre = df.iloc[max(0, a - int(1.0 * FS_CDPR)):a][[f"len_{i}" for i in range(1, 9)]].to_numpy(float)
        dldt = (pre[-1] - pre[0]) / max(len(pre) - 1, 1) * FS_CDPR if len(pre) > 1 else np.zeros(8)
        out.append(Dwell(k, a / FS_CDPR, b / FS_CDPR,
                         seg[[f"len_{i}" for i in range(1, 9)]].mean().to_numpy(float),
                         seg[[f"ten_{i}" for i in range(1, 9)]].mean().to_numpy(float),
                         seg[[f"tenf_{i}" for i in range(1, 9)]].mean().to_numpy(float),
                         seg[[f"tenf_{i}" for i in range(1, 9)]].std().to_numpy(float), stat_ok, dldt))
    return out


def load_vicon(path: str):
    """Return per-frame platform position (N,3) m and rotation (N,3,3) in the CDPR (floor) frame."""
    raw = pd.read_csv(path, skiprows=5, header=None).to_numpy(float)
    qm, pm = raw[:, 2:6], raw[:, 6:9] / 1000.0             # marker plate: quaternion, position (mm)
    qf, pf = raw[:, 9:13], raw[:, 13:16] / 1000.0          # floor object = robot frame
    ok = np.isfinite(qm).all(1) & np.isfinite(qf).all(1) & (np.abs(qm).sum(1) > 0)
    qm, pm, qf, pf = qm[ok], pm[ok], qf[ok], pf[ok]
    Rvm = Rotation.from_quat(qm).as_matrix(); Rvc = Rotation.from_quat(qf).as_matrix()      # scipy uses xyzw
    p_vp = pm + np.einsum("nij,j->ni", Rvm, R_M_PM)                                         # platform centre, vicon frame
    pos = np.einsum("nji,nj->ni", Rvc, p_vp - pf)                                            # R_vc^T (p - p_vc)
    rot = np.einsum("nji,njk->nik", Rvc, Rvm)                                                # R_vc^T R_vm
    return pos, rot


def vicon_speed(pos: np.ndarray) -> np.ndarray:
    v = np.gradient(pos, 1 / FS_VICON, axis=0); sp = np.linalg.norm(v, axis=1)
    return np.convolve(sp, np.ones(10) / 10, mode="same")


def estimate_lag(df: pd.DataFrame, pos: np.ndarray, speed_thresh: float = 0.008) -> float:
    """Lag such that vicon_time = cdpr_time + lag, from cross-correlating the robot 'stopped' flag with Vicon stillness."""
    stopped = df["stopped"].to_numpy(float)[::5]
    still = (vicon_speed(pos) < speed_thresh).astype(float)
    a, b = stopped - stopped.mean(), still - still.mean()
    n = len(a) + len(b) - 1
    xc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lags = np.arange(n); lags[lags > n // 2] -= n
    return lags[np.argmax(xc)] / FS_VICON


def attach_vicon(cd: list[Dwell], pos: np.ndarray, rot: np.ndarray, lag: float, wps: np.ndarray, tail_s: float = 1.5):
    """For each robot dwell, average the Vicon pose over the dwell's last tail_s seconds (shifted by lag)."""
    for k, d in enumerate(cd):
        if k < len(wps): d.planned = wps[k, :3]
        i1 = int(round((d.t1 + lag) * FS_VICON)); i0 = int(round((max(d.t0, d.t1 - tail_s) + lag) * FS_VICON))
        i0, i1 = max(i0, 0), min(i1, len(pos))
        if i1 - i0 < int(0.5 * FS_VICON):
            continue
        d.pos, d.pos_std = pos[i0:i1].mean(0), pos[i0:i1].std(0)
        d.rot = Rotation.from_matrix(rot[i0:i1]).mean().as_matrix()
    return [d for d in cd if d.pos is not None]


def load_run(tag: str, npts: int, cpath: str, vpath: str):
    df = load_cdpr_log(cpath); cd = cdpr_dwells(df)
    pos, rot = load_vicon(vpath); lag = estimate_lag(df, pos)
    dw = attach_vicon(cd, pos, rot, lag, waypoints(npts))
    return dw, {"n_cdpr": len(cd), "lag_s": lag, "T_cdpr": len(df) / FS_CDPR, "T_vicon": len(pos) / FS_VICON}
