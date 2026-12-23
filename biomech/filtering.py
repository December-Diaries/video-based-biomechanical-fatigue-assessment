"""Stage 3: FFT-guided adaptive cutoff + Butterworth low-pass filtering.

Exactly the method in the final original scripts (``review finalfinal.py``,
report §3.4.2-3.4.4, Appendix): FFT of each Y signal, last spectral peak
above 10% of max, then the first frequency after it where the magnitude
stays below 1.5% of max; cutoff clipped to 6 Hz. The same cutoff is then
applied (2nd-order Butterworth, zero-phase ``filtfilt``) to x, y and z.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

# Upper-body joints used for angles/kinematics (MediaPipe indices).
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24]
JOINT_NAMES = {
    11: "Left Shoulder", 12: "Right Shoulder",
    13: "Left Elbow", 14: "Right Elbow",
    15: "Left Wrist", 16: "Right Wrist",
    23: "Left Hip", 24: "Right Hip",
}
MAX_CUTOFF_HZ = 6.0


def estimate_cutoff(signal: np.ndarray, fps: float, max_cutoff: float = MAX_CUTOFF_HZ):
    """Adaptive FFT cutoff for one signal, or None if none can be justified."""
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    if n < 16 or not np.any(signal):
        return None
    fft_vals = np.fft.fft(signal - np.mean(signal))
    fft_freqs = np.fft.fftfreq(n, d=1.0 / fps)
    mag = np.abs(fft_vals) / n
    pos = fft_freqs > 0
    mag_pos, freq_pos = mag[pos], fft_freqs[pos]
    if mag_pos.max() <= 0:
        return None
    peaks, _ = find_peaks(mag_pos, height=0.1 * mag_pos.max())
    if len(peaks) == 0:
        return None
    tiny = 0.015 * mag_pos.max()
    for i in range(peaks[-1] + 1, len(mag_pos)):
        if mag_pos[i] < tiny and np.all(mag_pos[i:] < tiny):
            return min(float(freq_pos[i]), max_cutoff)
    return None


def butterworth_lowpass(data, cutoff, fs: float, order: int = 2) -> np.ndarray:
    """Zero-phase low-pass; returns the raw signal if no cutoff applies."""
    data = np.asarray(data, dtype=float)
    if cutoff is None or cutoff <= 0:
        return data.copy()
    nyq = 0.5 * fs
    wn = min(max(cutoff / nyq, 1e-3), 0.99)
    b, a = butter(order, wn, btype="low", analog=False)
    if len(data) <= 3 * max(len(a), len(b)):  # filtfilt would fail / pad wildly
        return data.copy()
    return filtfilt(b, a, data)


def apply_filters(df: pd.DataFrame, fps: float, joints=JOINTS):
    """Add ``lm{n}_{x,y,z}_filt`` columns; return (df, {lm{n}_y: cutoff})."""
    df = df.copy()
    cutoffs = {}
    for n in joints:
        col = f"lm{n}_y"
        cutoffs[col] = estimate_cutoff(df[col].values, fps) if col in df.columns else None
    for n in joints:
        cutoff = cutoffs.get(f"lm{n}_y")
        for ax in ("x", "y", "z"):
            col = f"lm{n}_{ax}"
            if col in df.columns:
                df[f"{col}_filt"] = butterworth_lowpass(df[col].values, cutoff, fps)
    return df, cutoffs
