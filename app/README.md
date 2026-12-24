# Fatigue Guard — mobile live movement-safety app

Fatigue Guard is an installable **Progressive Web App (PWA)** that runs entirely on the
phone/laptop in the browser:

- **Live camera mode** — opens the phone/computer camera, tracks your pose on-device with
  MediaPipe, counts reps, and warns when your form degrades enough that you should stop.
- **Video-file mode** — choose an existing video from your device; it plays while the same
  streaming pipeline analyses every frame and shows the live verdict.

No video or landmark data leaves the device. The pose model is downloaded once and cached
by the service worker.

## Fatigue definition (safety-oriented)

We define the **fatigue state** as:

> *A sustained loss of safe movement control/capacity during the set, where continuing the
> exercise is likely to increase injury risk.*

This is deliberately different from "muscle is tired". It is an on-camera screening rule
anchored on forms of movement degradation that matter for injury risk, compared with the
user's own first **3 calibration reps**:

| Signal | Warning threshold | Why |
|---|---|---|
| **Velocity loss** | mean concentric speed ≥ 30% slower than the fastest rep so far | Within-set velocity loss is a validated neuromuscular-fatigue indicator in resistance training (20–50% ranges are used in velocity-based training; see Sánchez-Medina & González-Badillo 2011, Pareja-Blanco et al. 2017, and the 2022 Sports Medicine systematic review). |
| **ROM loss** | average joint range of motion (both elbows + both shoulders) ≥ 15% below baseline | Shrinking range = partial reps / technique breakdown. |
| **Tempo rise** | rep cycle duration ≥ 50% longer than baseline | Slow grinding reps / long stalls. |
| **Control loss** | jerk variability (std of jerk) ≥ 100% above baseline | Jerky, bouncing or poorly controlled reps (note: slower reps usually have lower jerk, so this can be negative). |

Per rep, each threshold that is crossed counts as one **warning sign**. The app declares
**FATIGUE REACHED (STOP)** when:

1. **Two consecutive reps** each have **≥ 2 warning signs**, or
2. **One rep loses ≥ 30% of its range of motion** (severe form failure).

A single warning sign, or one rep with multiple signs not yet repeated, produces **CAUTION**
only. The alert is therefore about *safe continuation*, not a diagnosis. The thresholds are
centralised in `pipeline.js` (`DEFAULT_CONFIG.thresholds`) so they can be recalibrated when
labelled data (bar velocity, RPE, task failure) is collected.

**Disclaimer:** Fatigue Guard is a screening/coaching aid, not a medical device. Stop
immediately if you feel pain, dizziness or lose control.

Supported exercises: **Pull-up**, **Shoulder press**, **Push-up**.

Push-up rep definition: elbow angle **straight (~180°, threshold 155°) → bent (≤125°) → straight (≥155°)**; the repetition is counted the moment the elbow returns to straight. Side-on framing uses the visible arm (occluded far arm ignored). For push-ups, side-on
camera framing is supported — the hidden far arm is ignored and the visible arm drives
elbow-angle/ROM checks.

## How it works (`pipeline.js` + `app.js`)

1. MediaPipe Tasks Vision `PoseLandmarker` (lite model, on-device WASM/WebGL) returns 33
   landmarks per video frame.
2. Landmarks are smoothed with a causal two-stage low-pass filter (5–6 Hz) and converted to
   aspect-corrected 2D coordinates.
3. Joint angles: elbow (shoulder–elbow–wrist) and shoulder (hip–shoulder–elbow).
4. Movement coordinate: shoulder↔wrist reach normalised by torso length (scale-invariant);
   `phase` polarity is selected by exercise (`pull-up` vs `shoulder press`).
5. Online rep state machine (`ground → up → down`) detects full cycles with hysteresis,
   rejects non-exercise movement with exercise-specific pose gates, and measures each rep:
   duration, mean concentric velocity, joint RoM, jerk std, asymmetry.
6. Baseline = median of first 3 valid reps (fastest rep used as velocity reference).
7. Safety rules above produce `CALIBRATING → SAFE / CAUTION → STOP`; the UI shows the four
   live indicator bars, rep count, vibration + sound alert, and a STOP banner.

## Run locally

Requires any static file server (no build step):

```bash
cd /path/to/video-biomechanical-fatigue
python3 -m http.server 8080
# open http://localhost:8080/app/
```

- **Camera** requires a secure context. `http://localhost` is accepted by browsers; on a
  phone use the deployed HTTPS GitHub Pages URL (or another HTTPS tunnel).
- **Video file** mode works on localhost too.

### Camera permission handling

- The app requests `getUserMedia` immediately on the **Start Live Camera** tap (before
  loading the pose model) so mobile browsers keep the user gesture and show the permission
  prompt.
- It queries the browser Permissions API where supported, shows a notice when camera access
  is blocked, and opens a guided helper with browser-specific steps (Android Chrome, iOS
  Safari, desktop) plus a **Try Camera Again** button.
- It detects in-app browsers (WhatsApp/Instagram/Facebook/etc.) and tells the user to open
  the page in Chrome or Safari, since those webviews often block camera prompts.
- Missing/insecure context, no-camera and camera-busy errors each get their own guidance.

## Deploy (GitHub Pages)

A workflow is included at `.github/workflows/pages.yml` that publishes the `app/` folder.
In the GitHub repo: **Settings → Pages → Source: GitHub Actions**, then push to `main`.
The app will be served at `https://<owner>.github.io/<repo>/`.

Phone installation: open the HTTPS URL in Chrome/Safari and choose **Add to Home screen**.
It launches standalone and caches the model for offline use after first load.

## Files

```
app/
  index.html          mobile-first UI
  styles.css          responsive dark theme
  app.js              camera/video loop, MediaPipe glue, UI, alerts
  pipeline.js         pure JS streaming filter/rep/safety engine (testable in Deno)
  manifest.webmanifest, sw.js   PWA install/offline
  icons/              app icons
  models/pose_landmarker_lite.task
  vendor/mediapipe/   pinned @mediapipe/tasks-vision 0.10.14 + WASM
```

## Validation done

- Replayed landmark streams from seven recorded clips in the JS engine:
  - 41-rep pull-up set → STOP during late fatigued reps
  - 15-rep weighted pull-up set → STOP at rep 13 (late slowdown + ROM/velocity loss)
  - non-fatigued / short clips → no STOP
- Real Chromium end-to-end tests: uploaded-video analysis reached STOP with banner/alert;
  fake-camera live mode completed calibration and reached SAFE with overlay + rep counting.

## Limitations

- 2D camera angles are view-dependent; keep the whole body (shoulders–hips–wrists) in frame
  and use a stable side/front view.
- Baseline needs 3 valid reps; a sustained STOP needs at least 5 completed reps (3 baseline +
  2 consecutive high-risk reps). Single severe form failure can stop earlier.
- Thresholds are conservative starting points informed by velocity-loss/technique-breakdown
  evidence, not clinically validated cutoffs. Recalibrate against labelled data before
  claiming medical accuracy.
