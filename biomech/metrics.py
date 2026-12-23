"""Stage 6: per-rep and overall feature aggregation (report §3.7, Table 4.1).

Column names follow the original ``per_rep_summary_metrics.csv`` /
``overall_signal_summary.csv`` (``rom.py``), plus jerk statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .kinematics import arc_length

ANGLE_COLS = {
    "Left Elbow": "left_elbow_angle_filt",
    "Right Elbow": "right_elbow_angle_filt",
    "Left Shoulder": "left_shoulder_angle_filt",
    "Right Shoulder": "right_shoulder_angle_filt",
}
SHOULDER_KINEM = {"Left": 11, "Right": 12}
_KINEM_LABELS = (("Velocity", "_v"), ("Accel", "_a"), ("Jerk", "_j"))


def _angle_stats(seg: pd.DataFrame, out: dict) -> None:
    for name, col in ANGLE_COLS.items():
        arr = seg[col].values if col in seg else np.array([])
        out[f"{name} Mean Angle"] = float(np.mean(arr)) if len(arr) else np.nan
        out[f"{name} Min Angle"] = float(np.min(arr)) if len(arr) else np.nan
        out[f"{name} Max Angle"] = float(np.max(arr)) if len(arr) else np.nan
        out[f"{name} RoM"] = out[f"{name} Max Angle"] - out[f"{name} Min Angle"]


def _shoulder_stats(seg: pd.DataFrame, out: dict, per_rep_style: bool = False) -> None:
    """per_rep_style=False -> 'Left Shoulder Mean Velocity' (overall CSV);
    True -> 'Left Mean Velocity' (original per-rep CSV)."""
    t = seg["time_s"].values if len(seg) else np.array([])
    for side, n in SHOULDER_KINEM.items():
        base = side if per_rep_style else f"{side} Shoulder"
        for label, suffix in _KINEM_LABELS:
            col = f"lm{n}_y_filt{suffix}"
            vals = seg[col].values if col in seg else np.array([])
            out[f"{base} Mean {label}"] = float(np.mean(vals)) if len(vals) else np.nan
            out[f"{base} Max {label}"] = float(np.max(np.abs(vals))) if len(vals) else np.nan
            out[f"{base} Std {label}"] = float(np.std(vals)) if len(vals) else np.nan
        vcol = f"lm{n}_y_filt_v"
        arc_key = f"{base} Arc Length" if per_rep_style else f"{base} Arc Length (Y vel)"
        out[arc_key] = arc_length(t, seg[vcol].values) if vcol in seg else 0.0


def overall_metrics(df: pd.DataFrame, video_name: str, fps: float, n_reps: int,
                    move_start: int, move_end: int) -> dict:
    """Whole-signal summary, mirroring ``rom.py`` / report Table 4.1."""
    out: dict = {
        "Video": video_name,
        "FPS": fps,
        "Duration_sec": float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) if len(df) else 0.0,
        "Movement_Duration_sec": float(df["time_s"].iloc[move_end] - df["time_s"].iloc[move_start]) if len(df) else 0.0,
        "NumFrames": int(len(df)),
        "Reps_Detected": int(n_reps),
    }
    _angle_stats(df, out)
    _shoulder_stats(df, out)
    out["Shoulder RoM Asymmetry"] = abs(out["Left Shoulder RoM"] - out["Right Shoulder RoM"])
    out["Elbow RoM Asymmetry"] = abs(out["Left Elbow RoM"] - out["Right Elbow RoM"])
    return out


_PER_REP_COLS = [
    "Rep", "Start Frame", "End Frame", "Rep Duration (s)",
    "Left Elbow Mean Angle", "Left Elbow Min Angle", "Left Elbow Max Angle", "Left Elbow RoM",
    "Right Elbow Mean Angle", "Right Elbow Min Angle", "Right Elbow Max Angle", "Right Elbow RoM",
    "Left Shoulder Mean Angle", "Left Shoulder Min Angle", "Left Shoulder Max Angle", "Left Shoulder RoM",
    "Right Shoulder Mean Angle", "Right Shoulder Min Angle", "Right Shoulder Max Angle", "Right Shoulder RoM",
    "Left Mean Velocity", "Left Max Velocity", "Left Std Velocity", "Left Arc Length",
    "Right Mean Velocity", "Right Max Velocity", "Right Std Velocity", "Right Arc Length",
    "Left Mean Accel", "Left Max Accel", "Left Std Accel",
    "Right Mean Accel", "Right Max Accel", "Right Std Accel",
    "Left Mean Jerk", "Left Max Jerk", "Left Std Jerk",
    "Right Mean Jerk", "Right Max Jerk", "Right Std Jerk",
    "Shoulder RoM Asymmetry", "Elbow RoM Asymmetry",
]


def per_rep_metrics(df: pd.DataFrame, boundaries) -> pd.DataFrame:
    """One row per interval between successive rep boundaries (original CSV layout)."""
    rows = []
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        seg = df.iloc[s:e + 1]
        row = {
            "Rep": i + 1,
            "Start Frame": int(df["frame"].iloc[s]),
            "End Frame": int(df["frame"].iloc[e]),
            "Rep Duration (s)": float(df["time_s"].iloc[e] - df["time_s"].iloc[s]),
        }
        _angle_stats(seg, row)
        _shoulder_stats(seg, row, per_rep_style=True)
        row["Shoulder RoM Asymmetry"] = abs(row["Left Shoulder RoM"] - row["Right Shoulder RoM"])
        row["Elbow RoM Asymmetry"] = abs(row["Left Elbow RoM"] - row["Right Elbow RoM"])
        rows.append(row)
    return pd.DataFrame(rows, columns=_PER_REP_COLS) if rows else pd.DataFrame(columns=_PER_REP_COLS)
