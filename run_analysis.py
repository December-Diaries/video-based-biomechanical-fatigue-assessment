#!/usr/bin/env python3
"""CLI: analyse one exercise video, or batch-process a folder of videos.

Examples:
    python run_analysis.py "input folder/pull Up/pull up_3.mp4"
    python run_analysis.py "input folder/pull Up" --output-dir results/pullups
    python run_analysis.py a.mp4 b.mp4 --output-dir results --no-plots
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from biomech.pipeline import analyze_video  # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}


def collect_videos(inputs: list[str]) -> list[Path]:
    videos: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            videos.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_SUFFIXES))
            videos.extend(sorted(f for f in p.glob("*/*") if f.suffix.lower() in VIDEO_SUFFIXES))
        elif p.is_file():
            videos.append(p)
        else:
            raise FileNotFoundError(f"No such file or directory: {raw}")
    return videos


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="video file(s) and/or folder(s) containing videos")
    ap.add_argument("--output-dir", default="results", help="output directory (default: results)")
    ap.add_argument("--fps", type=float, default=None, help="override fps (default: read from video)")
    ap.add_argument("--no-plots", action="store_true", help="skip PNG plots")
    ap.add_argument("--min-detection-confidence", type=float, default=0.5)
    ap.add_argument("--min-tracking-confidence", type=float, default=0.5)
    ap.add_argument("--fatigue-threshold", type=float, default=0.5,
                    help="fatigue score threshold 0-1 (default 0.5 = 50/100)")
    args = ap.parse_args(argv)

    videos = collect_videos(args.inputs)
    if not videos:
        print("No videos found.", file=sys.stderr)
        return 2
    out = Path(args.output_dir)
    summaries, failures = [], []
    for video in videos:
        try:
            summaries.append(analyze_video(
                video, out, fps_override=args.fps, make_plots=not args.no_plots,
                min_detection_confidence=args.min_detection_confidence,
                min_tracking_confidence=args.min_tracking_confidence,
                fatigue_threshold=args.fatigue_threshold))
        except Exception as exc:  # keep batch going, report at the end
            print(f"FAILED {video}: {exc}", file=sys.stderr)
            failures.append({"video": video.name, "error": str(exc)})

    if summaries:
        rows = []
        for s in summaries:
            row = {"Video": s["video"], "FPS": s["fps"], "NumFrames": s["frames_total"],
                   "Duration_sec": s["duration_s"], "Reps_Detected": s["reps_detected"],
                   "Fatigue_Status": s["fatigue"]["status"],
                   "Fatigue_Onset_Rep": s["fatigue"]["onset_rep"],
                   "Final_Fatigue_Score": s["fatigue"]["final_score_pct"]}
            for k in ("Left Elbow RoM", "Right Elbow RoM", "Left Shoulder RoM", "Right Shoulder RoM",
                      "Left Shoulder Arc Length (Y vel)", "Right Shoulder Arc Length (Y vel)",
                      "Left Shoulder Max Velocity", "Right Shoulder Max Velocity",
                      "Shoulder RoM Asymmetry", "Elbow RoM Asymmetry"):
                row[k] = s["overall"].get(k)
            rows.append(row)
        batch = pd.DataFrame(rows)
        batch.to_csv(out / "batch_summary.csv", index=False)
        print(f"\nWrote {out / 'batch_summary.csv'} ({len(batch)} video(s))")
    if failures:
        pd.DataFrame(failures).to_csv(out / "failures.csv", index=False)
        print(f"{len(failures)} video(s) failed; see {out / 'failures.csv'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
