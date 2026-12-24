# Video-Based Biomechanical Assessment of Fatigue During Upper Body Exercises

A non-invasive, video-only framework that quantifies how exercise technique
degrades with fatigue — no wearables, no manual supervision. Pose landmarks
are extracted with Google MediaPipe, cleaned with FFT-guided adaptive
filtering, and turned into joint angles, displacement / velocity /
acceleration / jerk, arc length, range of motion (RoM) and left–right
asymmetry, with automatic repetition segmentation.

Two exercise types are compared (project report, Nov 2025):

- **Pull-up** — unloaded / bodyweight
- **Shoulder press** — loaded (external weight)

Authors: Ananya M, Sivaprakash S.

## Pipeline

`video → pose landmarks → FFT/Butterworth filtering → kinematics + joint angles
→ movement window + rep segmentation → per-rep & overall metrics → plots/CSV`

1. **Pose estimation** (`biomech/pose.py`) — MediaPipe Pose, all 33 landmarks
   (x, y, z, visibility) per frame. FPS is read from the video (the original
   scripts hardcoded 30). Frames with no detection are kept on the time axis
   and linearly interpolated instead of dropped.
2. **Filtering** (`biomech/filtering.py`) — for each upper-body joint
   (11–16, 23, 24), an FFT-based cutoff is estimated from the Y signal
   (last peak above 10% of max; first frequency after it staying below 1.5%),
   clipped to 6 Hz, then applied as a 2nd-order zero-phase Butterworth
   low-pass to x, y and z. FFT and PSD overlays are plotted to justify cutoffs.
3. **Kinematics** (`biomech/kinematics.py`) — displacement from the first
   filtered sample; 5-point-stencil velocity, acceleration and jerk
   (jerk = derivative of acceleration) for landmarks 11–16; elbow angles
   (shoulder–elbow–wrist) and shoulder angles (hip–shoulder–elbow) from
   filtered XYZ; velocity-curve arc length per rep.
4. **Segmentation** (`biomech/segmentation.py`) — movement window from the
   5%-of-max left-shoulder velocity threshold; rep boundaries are cycle
   extrema proposed from three signals (detrended shoulder/elbow Y
   displacement and smoothed left-elbow angle, prominence-based peaks) and
   kept only where at least two signals agree — the report's combined
   velocity + angle method. Each kept extremum is the top of one repetition
   (pull-up top / overhead lockout), so the rep count equals the number of
   detected extrema; per-rep windows split midway between successive extrema
   with outer edges half a cycle past the first/last extremum (clamped to
   the movement window), so each rep covers one full cycle.
5. **Metrics** (`biomech/metrics.py`) — per-rep angle mean/min/max/RoM,
   velocity/acceleration/jerk statistics, arc lengths and asymmetries;
   whole-video summary matching the report's Table 4.1 layout.
6. **Fatigue threshold** (`biomech/fatigue.py`) — per-rep 0–100 fatigue
   score vs the person's own first two reps + a sustained-exceedance rule
   that declares when fatigue is reached (see below).
7. **Plots** (`biomech/plots.py`) — FFT spectrum, PSD, filtered landmark Y,
   displacement with rep markers, per-shoulder kinematics & jerk, joint angles.

## Fatigue threshold

`biomech/fatigue.py` scores every rep 0–100 relative to the median of the
first two reps (baseline), averaging four normalised indicators:

| Indicator | Ratio (rep / baseline) | Full-scale change (component = 1) |
|---|---|---|
| ROM drop | mean of 4 joint RoMs | −12% |
| Velocity drop | mean max shoulder velocity | −20% |
| Jerk rise | mean std jerk | +80% |
| Duration rise | rep duration | +20% |

Component scores are clipped to 0–1 and averaged ×100. **Fatigue is declared
when the score is ≥ 50 on two consecutive reps** — the first of that run is
the fatigue onset rep. This persistence rule prevents one noisy rep from
triggering the alert; it was chosen because the project data is noisy (e.g.
`pull up_14.mp4` has one mid-set ROM spike, `shoulder press_1.MOV` drops for
several reps then partially recovers on the last). If only the final rep
scores ≥ 50 the result is "possible fatigue on final rep"; fewer than 3 reps
gives "insufficient reps".

Results on the sample clips we have:

| Clip | Reps | Outcome |
|---|---|---|
| `pull up_1.mp4` | 8 | **Fatigue reached at rep 7** (57%) |
| `shoulder press_13.mp4` | 5 | **Fatigue reached at rep 3** (61%) |
| `shoulder press_1.MOV` | 7 | No sustained trigger (isolated rep 6 = 50%, drops after) |
| `pull up_14.mp4` | 5 | Possible fatigue on final rep 5 (51%) |
| `pull up_20.mp4` | 4 | No fatigue (peak 13%) |
| `shoulder press_3.MOV` | 3 | No fatigue (peak 31%) |
| `pull up_12.mp4` | 2 | Insufficient reps |

The threshold is adjustable: `--fatigue-threshold 0.45` on the CLI (default
0.5). This is a heuristic calibrated on a small unlabelled dataset — treat
50 as a starting operating point, not a clinical cutoff. The message and
per-rep scores are printed to the terminal and written to
`<stem>_summary.json`, `<stem>_per_rep.csv` and `batch_summary.csv`.

> **Units note:** MediaPipe coordinates are normalised to the image
> (0–1), so velocities/accelerations/jerk are in *normalised units/sⁿ*
> (Y is in image-height fractions). They are comparable across videos of the
> same framing but are not calibrated metres/second.

## Usage

Requires Python 3.12 (MediaPipe's legacy `solutions.pose` API).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# single video
python run_analysis.py "path/to/pull up_3.mp4"

# whole folder (batch), optional flags
python run_analysis.py "path/to/pull Up" --output-dir results/pullups
python run_analysis.py a.mp4 b.mp4 --output-dir results --no-plots
python run_analysis.py video.mp4 --fps 30   # override container fps if wrong
python run_analysis.py video.mp4 --fatigue-threshold 0.45  # default 0.5
```

### Outputs (per video, in `--output-dir`)

| File | Contents |
|---|---|
| `<stem>_landmarks.csv` | Raw 33-landmark xyz + visibility per frame |
| `<stem>_kinematics.csv` | Filtered landmarks, disp/vel/acc/jerk, joint angles |
| `<stem>_per_rep.csv` | One row per rep: durations, angle stats/RoM, vel/acc/jerk stats, arc length, asymmetry, plus ratios, component scores and `Fatigue Score (0-100)` |
| `<stem>_summary.csv` | Whole-video metrics (metric/value), Table 4.1 layout |
| `<stem>_summary.json` | FPS, size, detection rate, cutoffs, movement window, rep extrema + rep windows, fatigue verdict (`fatigue` block), overall metrics |
| `plots/*.png` | FFT, PSD, landmark-Y, displacement+reps, kinematics, jerk, joint angles |
| `batch_summary.csv` | (folder runs) one row per video |

Sample outputs generated from the project dataset are in `results/`.

## Mobile app — Fatigue Guard (live camera + video files)

`app/` contains an installable, on-device Progressive Web App supporting pull-up, shoulder press and push-up that runs the pose,
streaming-filter, rep-detection and safety-fatigue logic in the browser (MediaPipe Tasks
Vision + pure JS):

- **Live camera mode:** phone/laptop camera → live skeleton overlay, rep count, four
  movement-quality indicators, vibration/sound warnings and a STOP alert.
- **Video-file mode:** choose any recorded exercise video; it plays while the same live
  pipeline analyses it and reports baseline, CAUTION and STOP states.
- All processing stays on-device (no upload); works offline after first load and installs
  to the home screen on Android/iOS.

**Fatigue definition (safety-oriented):** fatigue is treated as *a sustained loss of safe
movement control/capacity where continuing is likely to increase injury risk*, compared
with the user's first 3 calibration reps. Four warning signs are tracked: velocity loss
(≥30% vs fastest rep), ROM loss (≥15%), tempo/grinding rise (≥50% longer) and control loss
(jerk std +100%). Two consecutive reps with ≥2 signs — or one severe ≥30% ROM loss —
trigger **STOP**. The velocity-loss signal is informed by resistance-training
velocity-loss literature; the thresholds are conservative starting points and need
calibration against labelled data (see `app/README.md`).

Run locally:

```bash
python3 -m http.server 8080
# open http://localhost:8080/app/
```

Deploy: `.github/workflows/pages.yml` publishes `app/` to GitHub Pages on push to `main`
(enable **Settings → Pages → Source: GitHub Actions**). Then open the HTTPS Pages URL on a
phone and use **Add to Home screen**. See `app/README.md` for details.

## Repository layout

```
run_analysis.py          CLI (single video or folder batch)
biomech/
  pose.py                MediaPipe extraction + interpolation of missing frames
  filtering.py           FFT cutoff estimation + Butterworth low-pass
  kinematics.py          5-point derivatives, jerk, joint angles, arc length
  segmentation.py        movement window + rep extrema/windows
  metrics.py             per-rep and overall summaries
  fatigue.py             0-100 fatigue score + sustained-threshold verdict
  plots.py               all figures (saved to disk, never plt.show())
  pipeline.py            end-to-end orchestration
app/                     Fatigue Guard PWA (live camera + video-file mode)
  index.html, styles.css, app.js
  pipeline.js            browser-side streaming filter/rep/safety engine
  manifest.webmanifest, sw.js, icons/, vendor/, models/
results/                 sample pull-up & shoulder-press outputs
.github/workflows/       GitHub Pages deployment for app/
```

This codebase consolidates ~30 exploratory one-off scripts from the original
project (`review*.py`, `finalfinalfinal.py`, `MYFINAL.py`, `2-1-26.py`, …)
into the single pipeline above, keeping their algorithms and column schemas.
Fixes relative to those scripts: no hardcoded Windows paths or fps, missing
pose frames interpolated instead of dropped, jerk/arc-length computed from
the *filtered* (not raw) signal, vectorised angle computation, hip landmarks
(23/24) filtered with their own cutoffs, and plots saved to files.

## Data

Videos came from the public Workout/Fitness Video Dataset on Kaggle
(Hasyim Abdillah; ~652 clips, 22 exercises, ≈30 fps / 720p, 5–10 reps each).
Only pull-up and shoulder-press clips were used (≈26 + 17 videos). Videos are
**not** redistributed in this repo — download the dataset and point
`run_analysis.py` at your local copy.

## Limitations & future work

- Normalised coordinates ⇒ no absolute physical units without camera/subject
  calibration; cross-video comparisons assume similar framing.
- Rep segmentation is a displacement-valley heuristic validated visually on
  the project clips; very irregular fatigue reps may be missed/merged.
- No ground-truth fatigue labels: the report's proposed classifier
  (e.g. logistic regression on per-rep arc length / RoM features) is future
  work. The live app (`app/`) uses safety-oriented, heuristic thresholds that
  should be recalibrated against labelled data (RPE, bar velocity/task failure)
  and more exercises/subjects before being treated as a validated safety tool.
