"""Stage 1/2 of the report pipeline: MediaPipe pose estimation per frame.

Mirrors the original extraction (all 33 landmarks, x/y/z per frame) with two
robustness fixes from report §3.3.3: frames with no detection are kept as
NaN rows (so the time axis stays intact) and then linearly interpolated,
instead of being silently dropped.
"""
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

NUM_LANDMARKS = 33


def _make_pose(min_detection: float, min_tracking: float):
    """Legacy ``mp.solutions.pose`` used by the original project scripts."""
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "pose"):
        raise RuntimeError(
            "This mediapipe build has no legacy mp.solutions.pose API. "
            "Install a mediapipe 0.10.x build for your Python version "
            "(see requirements.txt, generated/tested on Python 3.12)."
        )
    return mp.solutions.pose.Pose(
        static_image_mode=False,
        min_detection_confidence=min_detection,
        min_tracking_confidence=min_tracking,
    )


def extract_landmarks(
    video_path: str,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> tuple[pd.DataFrame, float, int, int]:
    """Extract 33-landmark xyz (+visibility) time series from a video.

    Returns ``(df, fps, width, height)``. ``fps`` is read from the video
    container (the original scripts hardcoded 30); falls back to 30.
    Frames without a pose get NaN coordinates and are interpolated over.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    columns = ["frame"] + [
        f"lm{i}_{ax}" for i in range(NUM_LANDMARKS) for ax in ("x", "y", "z", "visibility")
    ]
    rows: list[list[float]] = []
    pose = _make_pose(min_detection_confidence, min_tracking_confidence)
    frame_num = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            row: list[float] = [float(frame_num)]
            if results.pose_landmarks:
                for lm in results.pose_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z, lm.visibility])
            else:
                row.extend([np.nan] * (NUM_LANDMARKS * 4))
            rows.append(row)
    finally:
        cap.release()
        pose.close()

    if frame_num == 0:
        raise ValueError(f"No frames read from {video_path}")
    df = pd.DataFrame(rows, columns=columns)
    df["detected"] = df["lm11_x"].notna().astype(int)  # before interpolation
    coord_cols = [c for c in columns if not c.endswith("visibility") and c != "frame"]
    df[coord_cols] = df[coord_cols].interpolate(limit_direction="both")
    return df, float(fps), width, height
