"""Stage 5: repetition segmentation (report §3.6, combining both methods).

Movement window: first/last frame where |left-shoulder Y velocity| exceeds
5% of its max (the original scripts' rule).

Rep boundaries: cycle extrema are proposed independently from three signals
— detrended (rolling-median baseline removed) left-shoulder Y displacement,
detrended left-elbow Y displacement, and the smoothed left elbow angle —
each via ``find_peaks`` with a *prominence* threshold (25% of range).
Candidates from different signals within 0.75 s are clustered; a cluster is
kept as a boundary only if at least two signals support it. Prominence +
detrending replace the original global height threshold, which missed
shallow late (fatigued) reps and broke when the displacement baseline
drifted. Reps are the intervals between successive kept boundaries, i.e.
complete cycles only; partial first/last cycles are excluded.
Positional (0-based) indices are used internally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def movement_window(df: pd.DataFrame, vel_col: str = "lm11_y_filt_v", frac: float = 0.05):
    vel = df[vel_col].abs()
    above = np.flatnonzero(vel.values > frac * vel.max())
    if len(above) == 0:
        return 0, len(df) - 1
    return int(above[0]), int(above[-1])


def smoothed_series(values: pd.Series, window: int = 7) -> pd.Series:
    return values.rolling(window=window, center=True, min_periods=1).mean().bfill().ffill()


def _detrended(smoothed: pd.Series, fps: float, baseline_s: float = 3.0) -> np.ndarray:
    w = int(baseline_s * fps)
    w = w + 1 if w % 2 == 0 else max(w, 3)
    baseline = smoothed.rolling(w, center=True, min_periods=1).median()
    return (smoothed - baseline).values


def _valleys(signal: np.ndarray, fps: float, prominence_frac: float = 0.25):
    rng = float(np.max(signal) - np.min(signal)) if len(signal) else 0.0
    if rng <= 0:
        return []
    peaks, _ = find_peaks(-signal, prominence=prominence_frac * rng,
                          distance=max(5, int(round(0.6 * fps))))
    return [int(p) for p in peaks]


def rep_boundaries(df: pd.DataFrame, fps: float):
    """Return (boundary_positions, smoothed_lm11_disp_series)."""
    smoothed_disp = smoothed_series(df["lm11_y_filt_actual_disp"])
    signals = {
        "shoulder_disp": _detrended(smoothed_disp, fps),
        "elbow_disp": _detrended(smoothed_series(df["lm13_y_filt_actual_disp"]), fps),
        "elbow_angle": smoothed_series(df["left_elbow_angle_filt"]).values,
    }
    candidates = {name: _valleys(sig, fps) for name, sig in signals.items()}

    # Cluster candidates across signals within 0.75 s; keep >=2-signal clusters.
    merged = sorted((pos, name) for name, ps in candidates.items() for pos in ps)
    tol = max(5, int(round(0.75 * fps)))
    clusters: list[list[tuple[int, str]]] = []
    for pos, name in merged:
        if clusters and pos - clusters[-1][0][0] <= tol:
            clusters[-1].append((pos, name))
        else:
            clusters.append([(pos, name)])
    boundaries = [int(np.median([p for p, _ in c])) for c in clusters
                  if len({n for _, n in c}) >= 2]

    if len(boundaries) < 2:  # fallback: single-signal displacement valleys
        boundaries = candidates["shoulder_disp"] or candidates["elbow_angle"]
    return sorted(boundaries), smoothed_disp
