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
drifted. Each kept extremum is the top of ONE repetition (e.g. the top of a
pull-up, the overhead lockout of a press), so the rep count equals the number
of detected extrema. Per-rep windows are the full cycles around each extremum:
cut midway between successive extrema, with the outer edges half a cycle
beyond the first/last extremum (clamped to movement start/end). Positional
(0-based) indices are used.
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

    if not boundaries:  # fallback: single-signal displacement valleys
        boundaries = candidates["shoulder_disp"] or candidates["elbow_angle"]
    return sorted(boundaries), smoothed_disp


def rep_segments(n_frames: int, centers, move_start: int, move_end: int):
    """One inclusive (start_idx, end_idx) window per rep extremum (top).

    Successive reps are split at the midpoint between their extrema; the
    outer edges extend half the nearest inter-rep interval beyond the
    first/last extremum, clamped to the movement window. This gives every
    extrema one full cycle (N extrema -> N reps) without dragging setup,
    weight re-racking, or post-set movement into the first/last rep.
    """
    centers = [int(c) for c in centers]
    if not centers:
        return []
    if len(centers) == 1:
        return [(max(0, int(move_start)), min(n_frames - 1, int(move_end)))]
    cuts = [int(round((a + b) / 2.0)) for a, b in zip(centers[:-1], centers[1:])]
    first_start = int(round(centers[0] - 0.5 * (centers[1] - centers[0])))
    last_end = int(round(centers[-1] + 0.5 * (centers[-1] - centers[-2])))
    starts = [max(int(move_start), first_start)] + cuts
    ends = cuts + [min(int(move_end), last_end)]
    windows = []
    for s, e in zip(starts, ends):
        s = max(0, min(s, n_frames - 1))
        e = max(s, min(e, n_frames - 1))
        windows.append((s, e))
    return windows
