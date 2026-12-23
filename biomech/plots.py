"""Stage 7: visualisations (report §3.8, Figs. 4.2-4.7).

Figures are saved to disk (the originals used ``plt.show()`` / later
``savefig`` at dpi=300 with font size 14; this uses dpi=200).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from .filtering import JOINT_NAMES
from .segmentation import smoothed_series

FS = 12
FFT_JOINTS = [11, 12, 13, 14, 15, 16]


def _fmt_cutoff(cutoff) -> str:
    return f"{cutoff:.2f} Hz" if cutoff is not None else "No cutoff"


def _overlay_movement(ax, df, move_start_t, move_end_t, rep_times):
    ax.axvspan(df["time_s"].iloc[0], move_start_t, color="gray", alpha=0.16)
    ax.axvspan(move_end_t, df["time_s"].iloc[-1], color="red", alpha=0.07)
    for t in rep_times:
        ax.axvline(x=t, color="blue", linestyle=":", alpha=0.7)
    ax.axvline(x=move_start_t, color="green", linestyle="--", label="Start move")
    ax.axvline(x=move_end_t, color="red", linestyle="--", label="End move")


def save_fft_psd(df: pd.DataFrame, fps: float, cutoffs: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 6))
    for n in FFT_JOINTS:
        col = f"lm{n}_y"
        if col not in df.columns:
            continue
        sig = df[col].values
        mag = np.abs(np.fft.fft(sig - np.mean(sig))) / len(sig)
        freqs = np.fft.fftfreq(len(sig), d=1.0 / fps)
        pos = freqs > 0
        cutoff = cutoffs.get(col)
        ax.plot(freqs[pos], mag[pos], label=f"{JOINT_NAMES[n]} (lm{n}) | cutoff: {_fmt_cutoff(cutoff)}")
        if cutoff is not None:
            ax.axvline(x=cutoff, color="red", linestyle="--", linewidth=1)
    ax.set_title("FFT Spectrum (All Landmarks Overlaid)", fontsize=FS)
    ax.set_xlabel("Frequency (Hz)", fontsize=FS); ax.set_ylabel("Magnitude", fontsize=FS)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout(); fig.savefig(out_dir / "fft_spectrum_all_landmarks.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    for n in FFT_JOINTS:
        col = f"lm{n}_y"
        if col not in df.columns:
            continue
        sig = df[col].values
        freqs, psd = welch(sig, fs=fps, nperseg=min(256, len(sig)))
        cutoff = cutoffs.get(col)
        ax.semilogy(freqs, psd, label=f"{JOINT_NAMES[n]} (lm{n}) | cutoff: {_fmt_cutoff(cutoff)}")
        if cutoff is not None:
            ax.axvline(x=cutoff, color="red", linestyle="--", linewidth=1)
    ax.set_title("PSD (All Landmarks Overlaid)", fontsize=FS)
    ax.set_xlabel("Frequency (Hz)", fontsize=FS); ax.set_ylabel("Power Spectral Density", fontsize=FS)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout(); fig.savefig(out_dir / "psd_all_landmarks.png", dpi=200); plt.close(fig)


def save_landmark_y(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 7))
    for n in FFT_JOINTS:
        col = f"lm{n}_y_filt"
        if col in df.columns:
            ax.plot(df["time_s"], df[col], label=f"{JOINT_NAMES[n]} (filtered)", linewidth=2)
    ax.set_xlabel("Time (s)", fontsize=FS); ax.set_ylabel("Y (filtered)", fontsize=FS)
    ax.set_title("Landmark Y over Time (Filtered)", fontsize=FS)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1)); ax.grid()
    fig.tight_layout(); fig.savefig(out_dir / "landmarkY_filtered.png", dpi=200); plt.close(fig)


def save_shoulder_kinematics(df, code, label, color, move, rep_times, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    move_start_t, move_end_t = move
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(f"{label} Kinematics (Filtered)")
    for ax, suffix, title in zip(
        axes,
        ["_y_filt_actual_disp", "_y_filt_v", "_y_filt_a"],
        ["Displacement Y", "Velocity Y", "Acceleration Y"],
    ):
        col = f"{code}{suffix}"
        ax.plot(df["time_s"], df[col], color=color)
        _overlay_movement(ax, df, move_start_t, move_end_t, rep_times)
        ax.set_ylabel(suffix); ax.set_title(f"{label}: {title}"); ax.grid(True); ax.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(); fig.subplots_adjust(top=0.92)
    fig.savefig(out_dir / f"{code}_kinematics.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["time_s"], df[f"{code}_y_filt_j"], label=f"{label} Jerk", color=color)
    _overlay_movement(ax, df, move_start_t, move_end_t, rep_times)
    ax.set_xlabel("Time (s)", fontsize=FS); ax.set_ylabel("Jerk (normalized units/s^3)", fontsize=FS)
    ax.set_title(f"{label} Jerk vs Time (5-point diff of acceleration)", fontsize=FS)
    ax.grid(True); ax.legend(fontsize=FS)
    fig.tight_layout(); fig.savefig(out_dir / f"{code}_jerk.png", dpi=200); plt.close(fig)


def save_displacement_with_reps(df, move, boundaries, out_dir: Path) -> None:
    """Report Fig. 3.9 style: left-shoulder displacement with rep markers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    move_start_t, move_end_t = move
    rep_times = [df["time_s"].iloc[b] for b in boundaries]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["time_s"], df["lm11_y_filt_actual_disp"], color="magenta", label="Left shoulder Y displacement")
    ax.plot(df["time_s"], smoothed_series(df["lm11_y_filt_actual_disp"]), color="black", linewidth=1, label="Smoothed (rolling 7)")
    _overlay_movement(ax, df, move_start_t, move_end_t, rep_times)
    ax.set_xlabel("Time (s)", fontsize=FS); ax.set_ylabel("Displacement (normalized units)", fontsize=FS)
    ax.set_title("Left Shoulder Displacement with Rep Boundaries", fontsize=FS)
    ax.grid(True); ax.legend(fontsize=FS)
    fig.tight_layout(); fig.savefig(out_dir / "displacement_with_reps.png", dpi=200); plt.close(fig)


def save_angles(df, move_by_side, rep_times, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    angles = [
        ("left_elbow_angle_filt", "Left Elbow Angle", "magenta", "lm11"),
        ("right_elbow_angle_filt", "Right Elbow Angle", "orange", "lm12"),
        ("left_shoulder_angle_filt", "Left Shoulder Angle", "purple", "lm11"),
        ("right_shoulder_angle_filt", "Right Shoulder Angle", "teal", "lm12"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (col, title, color, code) in zip(axes.flat, angles):
        ax.plot(df["time_s"], df[col], color=color, label=title)
        move_start_t, move_end_t = move_by_side[code]
        _overlay_movement(ax, df, move_start_t, move_end_t, rep_times)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Angle (deg)"); ax.set_title(f"{title} (Filtered, XYZ)")
        ax.grid(True); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "joint_angles.png", dpi=200); plt.close(fig)
