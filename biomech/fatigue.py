"""Fatigue threshold: when has a set reached fatigue?

Composite 0-100 fatigue score per rep, relative to the person's own first
two reps (baseline = median of reps 1-2), combining four kinematic declines
seen in the project data:

  ROM drop        1 - (mean of 4 joint RoMs / baseline)   full scale at -12%
  Velocity drop   1 - (max shoulder velocity / baseline)  full scale at -20%
  Jerk rise       std jerk / baseline - 1                 full scale at +80%
  Duration rise   rep duration / baseline - 1            full scale at +20%

Each component is clipped to [0, 1], the fatigue score is their mean x100.
A person is declared FATIGUE-REACHED at the first rep whose score is >= 50
and whose next rep is also >= 50 (sustained for 2 consecutive reps), so a
single noisy rep does not trigger the alert. If only the final rep crosses
50, the result is a warning ("possible fatigue") rather than a declaration.
Fewer than 3 reps cannot establish a trend -> "insufficient reps".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASELINE_REPS = 2
DEFAULT_THRESHOLD = 0.5          # 50 / 100
CONSECUTIVE_REPS = 2
FULL_SCALE = {"rom_drop": 0.12, "vel_drop": 0.20, "jerk_rise": 0.80, "dur_rise": 0.20}

_ROM_COLS = ["Left Shoulder RoM", "Right Shoulder RoM", "Left Elbow RoM", "Right Elbow RoM"]
_VEL_COLS = ["Left Max Velocity", "Right Max Velocity"]
_JERK_COLS = ["Left Std Jerk", "Right Std Jerk"]


def _ratio(series: pd.Series, base: float) -> pd.Series:
    if not np.isfinite(base) or base <= 0:
        return pd.Series(1.0, index=series.index)
    return (series / base).replace([np.inf, -np.inf], np.nan).fillna(1.0)


def assess_fatigue(per_rep: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD):
    """Return (per_rep + fatigue columns, report dict)."""
    out = per_rep.copy()
    n = len(out)
    base = out.head(min(BASELINE_REPS, n))

    def mean_cols(cols):
        return out[cols].mean(axis=1)

    def base_median(cols):
        return float(base[cols].mean(axis=1).median())

    ratios = {
        "ROM Ratio": _ratio(mean_cols(_ROM_COLS), base_median(_ROM_COLS)),
        "Velocity Ratio": _ratio(mean_cols(_VEL_COLS), base_median(_VEL_COLS)),
        "Jerk Ratio": _ratio(mean_cols(_JERK_COLS), base_median(_JERK_COLS)),
        "Duration Ratio": _ratio(out["Rep Duration (s)"], base_median(["Rep Duration (s)"])),
    }
    components = {
        "ROM Drop Score": ((1.0 - ratios["ROM Ratio"]) / FULL_SCALE["rom_drop"]).clip(0, 1),
        "Velocity Drop Score": ((1.0 - ratios["Velocity Ratio"]) / FULL_SCALE["vel_drop"]).clip(0, 1),
        "Jerk Rise Score": ((ratios["Jerk Ratio"] - 1.0) / FULL_SCALE["jerk_rise"]).clip(0, 1),
        "Duration Rise Score": ((ratios["Duration Ratio"] - 1.0) / FULL_SCALE["dur_rise"]).clip(0, 1),
    }
    score = (sum(components.values()) / len(components) * 100.0).round(1)
    for col, vals in ratios.items():
        out[col] = vals.round(3)
    for col, vals in components.items():
        out[col] = vals.round(3)
    out["Fatigue Score (0-100)"] = score
    out["Fatigue Threshold"] = int(round(threshold * 100))

    report = {
        "threshold_pct": int(round(threshold * 100)),
        "baseline_reps": min(BASELINE_REPS, n),
        "consecutive_reps": CONSECUTIVE_REPS,
        "full_scale_relative_change": FULL_SCALE,
        "final_rep": int(out["Rep"].iloc[-1]) if n else None,
        "final_score_pct": float(score.iloc[-1]) if n else None,
        "onset_rep": None,
        "onset_score_pct": None,
    }

    if n < 3:
        report["status"] = "insufficient_reps"
        report["message"] = (
            f"Not enough reps to assess fatigue ({n} detected; need at least 3)."
        )
        return out, report

    scores = score.values / 100.0
    onset_idx = None
    for i in range(n - CONSECUTIVE_REPS + 1):
        if all(scores[i + k] >= threshold for k in range(CONSECUTIVE_REPS)):
            onset_idx = i
            break

    if onset_idx is not None:
        rep_no = int(out["Rep"].iloc[onset_idx])
        pct = float(score.iloc[onset_idx])
        report.update(status="fatigue_reached", onset_rep=rep_no, onset_score_pct=pct,
                      message=(f"FATIGUE REACHED at rep {rep_no} of {n} "
                               f"(fatigue score {pct:.0f}% >= {report['threshold_pct']}%, "
                               f"sustained over {CONSECUTIVE_REPS} consecutive reps)."))
    elif scores[-1] >= threshold:
        rep_no = int(out["Rep"].iloc[-1])
        pct = float(score.iloc[-1])
        report.update(status="possible_fatigue",
                      message=(f"Possible fatigue on final rep {rep_no} of {n} "
                               f"(score {pct:.0f}% >= {report['threshold_pct']}%), but not "
                               f"sustained over {CONSECUTIVE_REPS} consecutive reps."))
    else:
        report.update(status="no_fatigue",
                      message=(f"No fatigue detected (no {CONSECUTIVE_REPS} consecutive reps "
                               f"at or above {report['threshold_pct']}%)."))
    return out, report
