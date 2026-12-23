"""Stage 4: displacement, 5-point velocity/acceleration/jerk, joint angles.

5-point stencils are the ones used throughout the original scripts
(report §3.5; jerk added in the 24-12-jerk / 31-12 / 2-1-26 iterations).
One fix: the original jerk (and arc length) were derived from the
*unfiltered* Y signal; here everything derives from the filtered signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KINEMATIC_JOINTS = [11, 12, 13, 14, 15, 16]  # Y disp/vel/acc/jerk


def five_point_first(y: np.ndarray, h: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    d = (-np.roll(y, -2) + 8 * np.roll(y, -1) - 8 * np.roll(y, 1) + np.roll(y, 2)) / (12 * h)
    if len(d) >= 4:
        d[:2] = 0.0
        d[-2:] = 0.0
    return d


def five_point_second(y: np.ndarray, h: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    d = (-np.roll(y, -2) + 16 * np.roll(y, -1) - 30 * y + 16 * np.roll(y, 1) - np.roll(y, 2)) / (12 * h**2)
    if len(d) >= 4:
        d[:2] = 0.0
        d[-2:] = 0.0
    return d


def add_kinematics(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    df = df.copy()
    h = 1.0 / fps
    for n in KINEMATIC_JOINTS:
        filt = f"lm{n}_y_filt"
        if filt not in df.columns:
            continue
        y = df[filt].values
        df[f"{filt}_actual_disp"] = y - y[0]
        df[f"{filt}_v"] = five_point_first(y, h)
        df[f"{filt}_a"] = five_point_second(y, h)
        df[f"{filt}_j"] = five_point_first(df[f"{filt}_a"].values, h)  # jerk = d(acc)/dt
    return df


def _angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b between a-b and c-b, vectorised over rows."""
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    cos = np.einsum("ij,ij->i", ba, bc) / np.where(denom == 0, np.nan, denom)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _pts(df: pd.DataFrame, n: int) -> np.ndarray:
    return df[[f"lm{n}_x_filt", f"lm{n}_y_filt", f"lm{n}_z_filt"]].values


def add_angles(df: pd.DataFrame) -> pd.DataFrame:
    """Elbow = shoulder-elbow-wrist; shoulder = hip-shoulder-elbow (report §3.5.4)."""
    df = df.copy()
    df["left_elbow_angle_filt"] = _angle_degrees(_pts(df, 11), _pts(df, 13), _pts(df, 15))
    df["right_elbow_angle_filt"] = _angle_degrees(_pts(df, 12), _pts(df, 14), _pts(df, 16))
    df["left_shoulder_angle_filt"] = _angle_degrees(_pts(df, 23), _pts(df, 11), _pts(df, 13))
    df["right_shoulder_angle_filt"] = _angle_degrees(_pts(df, 24), _pts(df, 12), _pts(df, 14))
    return df


def arc_length(t: np.ndarray, v: np.ndarray) -> float:
    """Arc length of the velocity-time curve, as in the original scripts."""
    if len(t) < 2:
        return 0.0
    return float(np.sum(np.sqrt(np.diff(t) ** 2 + np.diff(v) ** 2)))
