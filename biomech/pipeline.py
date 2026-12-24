"""End-to-end pipeline (report §3.10): video -> landmarks -> filtering ->
kinematics/angles -> segmentation -> per-rep + overall metrics -> plots/CSV."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots as plots_mod
from .fatigue import DEFAULT_THRESHOLD, assess_fatigue
from .filtering import apply_filters
from .kinematics import add_angles, add_kinematics
from .metrics import overall_metrics, per_rep_metrics
from .pose import extract_landmarks
from .segmentation import movement_window, rep_boundaries, rep_segments


def analyze_video(video_path, output_dir, fps_override=None, make_plots=True,
                  min_detection_confidence=0.5, min_tracking_confidence=0.5,
                  fatigue_threshold: float = DEFAULT_THRESHOLD) -> dict:
    video_path = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem

    # Stage 2: pose estimation
    df, fps, width, height = extract_landmarks(
        str(video_path), min_detection_confidence, min_tracking_confidence)
    if fps_override:
        fps = float(fps_override)
    detected_fraction = float(df["detected"].mean()) if len(df) else 0.0
    if detected_fraction < 0.1:
        raise ValueError(f"Pose detected in only {detected_fraction:.0%} of frames in {video_path}")
    df["time_s"] = (df["frame"] - 1) / fps
    df.to_csv(out_dir / f"{stem}_landmarks.csv", index=False)

    # Stage 3+4: filtering, kinematics, angles
    df, cutoffs = apply_filters(df, fps)
    df = add_kinematics(df, fps)
    df = add_angles(df)

    # Stage 5: segmentation
    move_start, move_end = movement_window(df)
    rep_extrema, smoothed = rep_boundaries(df, fps)  # one top per rep
    df["smoothed_shoulder_disp"] = smoothed.values
    rep_windows = rep_segments(len(df), rep_extrema, move_start, move_end)
    n_reps = len(rep_windows)
    move_times = (float(df["time_s"].iloc[move_start]), float(df["time_s"].iloc[move_end]))
    rep_times = [float(df["time_s"].iloc[b]) for b in rep_extrema]

    # Stage 6: metrics + fatigue threshold
    per_rep = per_rep_metrics(df, rep_windows)
    per_rep, fatigue = assess_fatigue(per_rep, threshold=fatigue_threshold)
    overall = overall_metrics(df, video_path.name, fps, n_reps, move_start, move_end)
    df.to_csv(out_dir / f"{stem}_kinematics.csv", index=False)
    per_rep.to_csv(out_dir / f"{stem}_per_rep.csv", index=False)
    pd.DataFrame({"metric": list(overall.keys()), "value": list(overall.values())}).to_csv(
        out_dir / f"{stem}_summary.csv", index=False)

    summary = {
        "video": video_path.name,
        "fps": fps,
        "width": width,
        "height": height,
        "frames_total": int(len(df)),
        "frames_detected_fraction": round(detected_fraction, 4),
        "duration_s": overall["Duration_sec"],
        "movement_window": {"start_frame": int(df["frame"].iloc[move_start]),
                            "end_frame": int(df["frame"].iloc[move_end]),
                            "start_s": move_times[0], "end_s": move_times[1]},
        "cutoffs_hz": {k: (round(v, 4) if v is not None else None) for k, v in cutoffs.items()},
        "rep_extrema_frames": [int(df["frame"].iloc[b]) for b in rep_extrema],
        "rep_extrema_times_s": [round(t, 3) for t in rep_times],
        "rep_windows_frames": [[int(df["frame"].iloc[s]), int(df["frame"].iloc[e])] for s, e in rep_windows],
        "reps_detected": n_reps,
        "fatigue": fatigue,
        "overall": {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in overall.items()},
    }
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Stage 7: plots
    if make_plots:
        plot_dir = out_dir / "plots"
        plots_mod.save_fft_psd(df, fps, cutoffs, plot_dir)
        plots_mod.save_landmark_y(df, plot_dir)
        plots_mod.save_displacement_with_reps(df, move_times, rep_extrema, plot_dir)
        move_by_side = {}
        for code, label, color in (("lm11", "Left Shoulder", "magenta"), ("lm12", "Right Shoulder", "teal")):
            s, e = movement_window(df, vel_col=f"{code}_y_filt_v")
            t = (float(df["time_s"].iloc[s]), float(df["time_s"].iloc[e]))
            move_by_side[code] = t
            plots_mod.save_shoulder_kinematics(df, code, label, color, t, rep_times, plot_dir)
        plots_mod.save_angles(df, move_by_side, rep_times, plot_dir)
        summary["plots_dir"] = str(plot_dir)

    print(f"{video_path.name}: {len(df)} frames @ {fps:g} fps, "
          f"pose in {detected_fraction:.0%} of frames, "
          f"{n_reps} rep(s) detected, "
          f"movement {move_times[0]:.2f}-{move_times[1]:.2f}s -> {out_dir}")
    print(f"  {fatigue['message']}")
    return summary
