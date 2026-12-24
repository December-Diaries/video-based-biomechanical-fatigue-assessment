/**
 * Live, browser-side movement safety / fatigue pipeline.
 *
 * Scope: exercises (pull-up, shoulder press, push-up) recorded from a phone
 * camera. Everything here is pure JavaScript (no DOM, no MediaPipe) so it can
 * be unit-tested / replayed offline and also imported by the browser app.
 *
 * ---------------------------------------------------------------------------
 * FATIGUE DEFINITION (safety-oriented)
 * ---------------------------------------------------------------------------
 * We define the fatigue state operationally as:
 *
 *   "A sustained loss of safe movement control / capacity during the set,
 *    where continuing the exercise is likely to increase injury risk."
 *
 * It is NOT a clinical or physiological measurement of muscle fatigue. It is
 * an on-camera screening rule built around four measurable degradation signs
 * compared with the user's own calibrated baseline (their first three reps):
 *
 *   1. Velocity loss  - mean concentric movement speed falls >= 30% below the
 *                       fastest rep so far (within-set velocity loss is a
 *                       validated neuromuscular-fatigue indicator in
 *                       resistance training; 20-50% is the range used in the
 *                       velocity-based training literature).
 *   2. ROM loss       - average joint range of motion falls >= 15% below
 *                       baseline (partial / shrinking reps -> technique
 *                       breakdown).
 *   3. Tempo/grind    - rep duration rises >= 50% above baseline (slow,
 *                       grinding reps with long pauses).
 *   4. Control loss   - jerk variability (std of jerk) rises >= 100% above
 *                       baseline (jerky / bouncing / loss of smooth control).
 *
 * A rep is "high risk" when at least 2 of the 4 signs are present.
 * We declare FATIGUE REACHED (STOP) when:
 *   - two consecutive reps are high risk, OR
 *   - a single rep loses >= 30% RoM (severe form failure).
 * A single high-risk rep or one isolated sign shows CAUTION only.
 *
 * These are conservative starting operating thresholds, not magic constants;
 * they are centralised in DEFAULT_CONFIG so they can be calibrated against
 * labelled data (RPE/task failure/bar velocity) later.
 */

export const EXERCISES = {
  pullup: {
    id: 'pullup',
    label: 'Pull-up',
    // reach = vertical-ish shoulder<->wrist distance normalised by torso.
    // At the top of a pull-up the hands are close to the shoulders, so reach
    // is smaller; multiplying by -1 makes "top" a local maximum of `phase`.
    polarity: -1,
    cue: 'Hang at arms length, then pull until your chin passes the bar.',
  },
  shoulder_press: {
    id: 'shoulder_press',
    label: 'Shoulder press',
    // Pressing overhead increases shoulder<->wrist distance, so top = larger
    // reach and polarity +1 makes "top" a local maximum of `phase`.
    polarity: 1,
    cue: 'Start with wrists near shoulders, press overhead until arms extend.',
  },
  pushup: {
    id: 'pushup',
    label: 'Push-up',
    // At the top of a push-up the arms are extended so shoulder<->wrist
    // distance is larger; at the bottom (chest near floor) it is smaller.
    polarity: 1,
    cue: 'Start in a high plank with arms straight, lower your chest toward the floor, then push back up.',
  },
};

export const DEFAULT_CONFIG = {
  // Causal smoothing (offline pipeline used 6 Hz zero-phase Butterworth).
  landmarkCutoffHz: 6.0,
  phaseCutoffHz: 5.0,
  derivativeCutoffHz: 3.5,
  torsoCutoffHz: 2.5,
  minVisibility: 0.35,
  // Pose gaps longer than this reset the current rep cycle (not the baseline).
  gapResetS: 1.2,
  // Rep detector
  initialSwing: 0.12,        // torso-normalised reach change to start a rep
  minAmplitude: 0.10,        // reject tiny jitter as reps
  minRepDurationS: 0.6,      // reject impossibly fast cycles
  minUpDurationS: 0.12,      // minimum bottom->top time
  bottomSettleS: 0.35,       // pause at bottom confirms the rep without next ascent
  // Push-up definition: elbow straight (~180) -> bent -> straight.
  pushupStraightDeg: 155,    // elbow angle considered straight
  pushupBentDeg: 125,        // elbow angle considered bent at bottom
  pushupMinBendDeg: 30,      // minimum straight-to-bent change
  swingFraction: 0.25,
  minSwingThreshold: 0.06,
  maxSwingThreshold: 0.25,
  // Baseline
  baselineReps: 3,
  // Safety / fatigue rule thresholds (relative to baseline)
  thresholds: {
    velocityLoss: 0.30,      // >=30% slower than fastest rep
    romLoss: 0.15,           // >=15% smaller average ROM
    durationRise: 0.50,      // >=50% longer rep
    jerkRise: 1.00,          // >=100% higher jerk std
    severeRomLoss: 0.30,     // >=30% ROM loss = immediate stop
    highRiskFlags: 2,        // >=2 simultaneous signs = high-risk rep
  },
  consecutiveHighRiskReps: 2,
};

const REQUIRED = [11, 12, 13, 14, 15, 16, 23, 24];
const ANGLE_KEYS = ['leftElbow', 'rightElbow', 'leftShoulder', 'rightShoulder'];

// Continuity-based left/right swap correction (frame-to-frame).
// Symmetric body pairs vote on whether current left/right ordering is swapped
// relative to the previous frame. If the crossed assignment is closer overall
// (same rule as correct_symmetric_swaps), all symmetric pairs are swapped
// together so the skeleton never gets partially mirrored/crossed lines.
const SWAP_COST_PAIRS = [
  [11, 12], [13, 14], [15, 16], [23, 24], [25, 26], [27, 28],
];
const SWAP_BODY_PAIRS = [
  [11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22],
  [23, 24], [25, 26], [27, 28], [29, 30], [31, 32],
  [1, 4], [2, 5], [3, 6], [7, 8], [9, 10],
];

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function median(values) {
  const arr = [...values].filter(Number.isFinite).sort((a, b) => a - b);
  if (!arr.length) return NaN;
  const mid = Math.floor(arr.length / 2);
  return arr.length % 2 ? arr[mid] : (arr[mid - 1] + arr[mid]) / 2;
}

function mean(values) {
  if (!values.length) return NaN;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function std(values) {
  if (values.length < 2) return 0;
  const m = mean(values);
  const variance = values.reduce((acc, v) => acc + (v - m) * (v - m), 0) / values.length;
  return Math.sqrt(variance);
}

function dist2D(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function angleDeg(a, b, c) {
  const abx = a.x - b.x, aby = a.y - b.y;
  const cbx = c.x - b.x, cby = c.y - b.y;
  const denom = Math.hypot(abx, aby) * Math.hypot(cbx, cby);
  if (!Number.isFinite(denom) || denom < 1e-9) return NaN;
  const cos = clamp((abx * cbx + aby * cby) / denom, -1, 1);
  return (Math.acos(cos) * 180) / Math.PI;
}

function emaAlpha(cutoffHz, dt) {
  if (!(cutoffHz > 0) || !(dt > 0)) return 1;
  return 1 - Math.exp(-2 * Math.PI * cutoffHz * dt);
}

/** Two cascaded first-order low-pass sections -> smooth causal filter. */
class Smoother2 {
  constructor(cutoffHz) {
    this.cutoffHz = cutoffHz;
    this.y1 = null;
    this.y2 = null;
  }
  reset() {
    this.y1 = null;
    this.y2 = null;
  }
  update(x, dt) {
    if (!Number.isFinite(x)) return this.y2 ?? x;
    if (this.y1 === null) {
      this.y1 = x;
      this.y2 = x;
      return x;
    }
    const a = emaAlpha(this.cutoffHz, dt);
    this.y1 += a * (x - this.y1);
    this.y2 += a * (this.y1 - this.y2);
    return this.y2;
  }
}

class Ema {
  constructor(cutoffHz) {
    this.cutoffHz = cutoffHz;
    this.value = null;
  }
  reset() {
    this.value = null;
  }
  update(x, dt) {
    if (!Number.isFinite(x)) return this.value ?? 0;
    if (this.value === null) {
      this.value = x;
      return x;
    }
    const a = emaAlpha(this.cutoffHz, dt);
    this.value += a * (x - this.value);
    return this.value;
  }
}

function mergeConfig(config = {}) {
  return {
    ...DEFAULT_CONFIG,
    ...config,
    thresholds: { ...DEFAULT_CONFIG.thresholds, ...(config.thresholds || {}) },
  };
}

function landmarkValue(lm, key, index) {
  if (!lm) return NaN;
  if (Array.isArray(lm)) return Number(lm[index]);
  return Number(lm[key]);
}

export const FATIGUE_TEXT = {
  definition:
    'Fatigue state = sustained loss of safe movement control/capacity during the set, ' +
    'where continuing is likely to increase injury risk. Compared with your first three reps, ' +
    'we watch for velocity loss, range-of-motion loss, grinding tempo and loss of control.',
  disclaimer:
    'Screening aid only — not a medical diagnosis. Stop immediately if you feel pain, dizziness or lose control.',
};

export class LiveAnalyzer {
  /**
   * @param {object} opts
   * @param {'pullup'|'shoulder_press'} [opts.exercise]
   * @param {number} [opts.aspect] videoWidth / videoHeight (aspect-corrected 2D coords)
   * @param {object} [opts.config]
   */
  constructor(opts = {}) {
    this.config = mergeConfig(opts.config);
    this.exercise = EXERCISES[opts.exercise] ? opts.exercise : 'pullup';
    this.aspect = opts.aspect > 0 ? opts.aspect : 16 / 9;
    this._initAll();
  }

  _initAll() {
    this.filters = new Map();
    this.torsoSmoother = new Smoother2(this.config.torsoCutoffHz);
    this.torso = null;
    this.torsoInitFrames = 0;
    this.lastT = null;
    this.prevPhase = null;
    this.vel = null;
    this.acc = null;
    this.jerk = 0;
    this.velSmoother = new Ema(this.config.derivativeCutoffHz);
    this.accSmoother = new Ema(this.config.derivativeCutoffHz);
    this.jerkSmoother = new Ema(this.config.derivativeCutoffHz);
    this.lastAngles = null;
    this.lastPhase = null;
    this.lastFrameSeen = null;
    this.swapPrev = null;
    this.resetSet(false);
    this._resetTail();
  }

  _resetTail() {
    this.status = 'idle';
    this.message = 'Camera ready. Position yourself, then tap Start Set.';
    this.stopLatched = false;
    this.stopInfo = null;
    this.prevHighRisk = false;
    this.lastIndicators = null;
    this.lastRep = null;
    this.repJustCompleted = null;
  }

  /** Reset everything, including filters (use when camera restarts). */
  reset() {
    this._initAll();
  }

  setExercise(exerciseId) {
    if (!EXERCISES[exerciseId]) return;
    this.exercise = exerciseId;
    // keep filters/baseline off -> changing exercise invalidates a set
    if (this.active) this.reset();
  }

  setAspect(aspect) {
    if (Number.isFinite(aspect) && aspect > 0) this.aspect = aspect;
  }

  /** Start a new set: clears baseline, reps, alerts; keeps tracking filters. */
  startSet(timeSec = null) {
    this.resetSet(true);
    if (Number.isFinite(timeSec)) this.lastSetStart = timeSec;
  }

  resetSet(active = false) {
    this.active = active;
    this.samples = [];
    this.reps = [];
    this.baseline = null;
    this.baselineRaw = [];
    this.referenceVelocity = null;
    this.status = active ? 'calibrating' : 'idle';
    this.message = active
      ? 'Calibrating baseline — complete 3 normal reps (0/3).'
      : 'Camera ready. Position yourself, then tap Start Set.';
    this.stopLatched = false;
    this.stopInfo = null;
    this.prevHighRisk = false;
    this.lastIndicators = null;
    this.lastRep = null;
    this.repJustCompleted = null;
    // rep-cycle state; initialised on next frame while active
    this.state = null;
    this.runningBottom = null;
    this.cycleStart = null;
    this.top = null;
    this.valley = null;
    this.lastAmplitude = null;
  }

  _getFilter(key) {
    let f = this.filters.get(key);
    if (!f) {
      f = new Smoother2(this.config.landmarkCutoffHz);
      this.filters.set(key, f);
    }
    return f;
  }

  _poseValid(landmarks) {
    if (!Array.isArray(landmarks) || landmarks.length < 25) return false;
    const okPoint = (idx, needVisibility = true) => {
      const lm = landmarks[idx];
      if (!lm) return false;
      const x = landmarkValue(lm, 'x', 0);
      const y = landmarkValue(lm, 'y', 1);
      const v = landmarkValue(lm, 'visibility', 3);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return false;
      if (needVisibility && Number.isFinite(v) && v < this.config.minVisibility) return false;
      return true;
    };
    if (this.exercise === 'pushup') {
      // Side-on push-up framing often hides the far arm (very low visibility),
      // so require shoulders + hips and at least ONE fully visible arm chain.
      for (const idx of [11, 12, 23, 24]) {
        if (!okPoint(idx, true)) return false;
      }
      const chainOk = (a, b, c) => okPoint(a, true) && okPoint(b, true) && okPoint(c, true);
      if (!chainOk(11, 13, 15) && !chainOk(12, 14, 16)) return false;
      return true;
    }
    for (const idx of REQUIRED) {
      if (!okPoint(idx, true)) return false;
    }
    return true;
  }

  _processMissing(t) {
    this.swapPrev = null;
    if (this.lastFrameSeen !== null && t - this.lastFrameSeen > this.config.gapResetS) {
      // Long occlusion: break the current cycle and derivatives so the next
      // valid frame does not create a velocity/jerk spike.
      this.prevPhase = null;
      this.vel = null;
      this.acc = null;
      this.jerk = 0;
      this.velSmoother.reset();
      this.accSmoother.reset();
      this.jerkSmoother.reset();
      if (this.active) {
        this.state = null;
        this.runningBottom = null;
        this.cycleStart = null;
        this.top = null;
        this.valley = null;
      }
    }
    return {
      hasPose: false,
      active: this.active,
      status: this.status,
      message: this.active ? this.message : 'Tracking lost — step into frame.',
      repCount: this.reps.length,
      baselineProgress: Math.min(this.reps.length, this.config.baselineReps),
      baselineReady: !!this.baseline,
      lastRep: this.lastRep,
      indicators: this.lastIndicators,
      repCompleted: null,
      angles: null,
      landmarks: null,
    };
  }

  /**
   * Correct accidental left/right swaps using continuity to the previous
   * frame (same distance rule as the reference `correct_symmetric_swaps`):
   * for each symmetric pair compare current-left/right positions with the
   * previous frame; if the crossed assignment is closer than the same-side
   * assignment, the frame is considered flipped. Shoulders, elbows, wrists,
   * hips, knees and ankles vote together, and the whole symmetric body is
   * swapped as one unit so the skeleton/torso can never become partially
   * mirrored or draw crossed limbs.
   */
  _correctSymmetricSwaps(landmarks, dt) {
    if (!this.swapPrev || dt > 0.35) this.swapPrev = {};
    const prev = this.swapPrev;
    const out = landmarks.slice();
    let score = 0;
    let valid = 0;
    for (const [li, ri] of SWAP_COST_PAIRS) {
      const lLm = out[li];
      const rLm = out[ri];
      if (!lLm || !rLm) continue;
      const xl = landmarkValue(lLm, 'x', 0);
      const yl = landmarkValue(lLm, 'y', 1);
      const xr = landmarkValue(rLm, 'x', 0);
      const yr = landmarkValue(rLm, 'y', 1);
      if (!Number.isFinite(xl) || !Number.isFinite(yl) ||
          !Number.isFinite(xr) || !Number.isFinite(yr)) continue;
      const prevL = prev[li];
      const prevR = prev[ri];
      if (!prevL || !prevR) continue;
      const sep = Math.hypot(prevL.x - prevR.x, prevL.y - prevR.y);
      if (sep < 0.008) continue;
      const d_rr = Math.hypot(xr - prevR.x, yr - prevR.y);
      const d_rl = Math.hypot(xl - prevR.x, yl - prevR.y);
      const d_ll = Math.hypot(xl - prevL.x, yl - prevL.y);
      const d_lr = Math.hypot(xr - prevL.x, yr - prevL.y);
      const same = d_ll + d_rr;
      const cross = d_rl + d_lr;
      score += (same - cross) / sep;
      valid += 1;
    }
    if (valid >= 2 && score > 0) {
      for (const [li, ri] of SWAP_BODY_PAIRS) {
        const tmp = out[li];
        out[li] = out[ri];
        out[ri] = tmp;
      }
    }
    for (const [li, ri] of SWAP_BODY_PAIRS) {
      const cL = out[li];
      const cR = out[ri];
      if (cL) prev[li] = { x: landmarkValue(cL, 'x', 0), y: landmarkValue(cL, 'y', 1) };
      if (cR) prev[ri] = { x: landmarkValue(cR, 'x', 0), y: landmarkValue(cR, 'y', 1) };
    }
    return out;
  }

  /**
   * Feed one camera frame.
   * @param {number} t timestamp in seconds (monotonic)
   * @param {Array} landmarks MediaPipe 33 landmarks ({x,y,z,visibility} or [x,y,z,visibility])
   * @returns {object} live state snapshot
   */
  processFrame(t, landmarks) {
    if (!Number.isFinite(t)) return this._processMissing(0);
    if (!this._poseValid(landmarks)) return this._processMissing(t);

    let dt = this.lastFrameSeen === null ? 1 / 30 : t - this.lastFrameSeen;
    if (!(dt > 0)) dt = 1 / 30;
    const dtClamped = clamp(dt, 0.001, 0.2);
    if (this.lastFrameSeen !== null && dt > this.config.gapResetS) {
      // reset cycle/derivatives after a gap, but still process current frame
      this.prevPhase = null;
      this.vel = null;
      this.acc = null;
      this.jerk = 0;
      this.velSmoother.reset();
      this.accSmoother.reset();
      this.jerkSmoother.reset();
      if (this.active) {
        this.state = null;
        this.runningBottom = null;
        this.cycleStart = null;
        this.top = null;
        this.valley = null;
      }
    }
    this.lastFrameSeen = t;

    // 0) Fix accidental left/right joint swaps by frame-to-frame continuity
    //    before smoothing/angles/overlay.
    const correctedLandmarks = this._correctSymmetricSwaps(landmarks, dt);

    // 1) Smooth required landmarks (normalized x, y) and build aspect-corrected points
    const pts = new Array(33);
    for (const idx of REQUIRED) {
      const lm = correctedLandmarks[idx];
      const fx = this._getFilter(`${idx}_x`).update(landmarkValue(lm, 'x', 0), dtClamped);
      const fy = this._getFilter(`${idx}_y`).update(landmarkValue(lm, 'y', 1), dtClamped);
      pts[idx] = { x: fx * this.aspect, y: fy };
    }

    // 2) Torso length (shoulder midpoint -> hip midpoint), scale normaliser
    const shMid = { x: (pts[11].x + pts[12].x) / 2, y: (pts[11].y + pts[12].y) / 2 };
    const hipMid = { x: (pts[23].x + pts[24].x) / 2, y: (pts[23].y + pts[24].y) / 2 };
    const torsoRaw = dist2D(shMid, hipMid);
    if (Number.isFinite(torsoRaw) && torsoRaw > 0.02 && torsoRaw < 2.5) {
      const torsoFiltered = this.torsoSmoother.update(torsoRaw, dtClamped);
      if (this.torsoInitFrames < 5) {
        this.torsoInitFrames += 1;
        this.torso = torsoRaw;
      } else {
        this.torso = torsoFiltered;
      }
    }
    const torso = this.torso && this.torso > 1e-4 ? this.torso : null;

    // 3) Joint angles (aspect-corrected image plane)
    const minVis = this.config.minVisibility;
    const visOk = (idx) => {
      const v = landmarkValue(correctedLandmarks[idx], 'visibility', 3);
      return !Number.isFinite(v) || v >= minVis;
    };
    const chainOk = (a, b, c) => visOk(a) && visOk(b) && visOk(c);
    let angles = {
      leftElbow: angleDeg(pts[11], pts[13], pts[15]),
      rightElbow: angleDeg(pts[12], pts[14], pts[16]),
      leftShoulder: angleDeg(pts[23], pts[11], pts[13]),
      rightShoulder: angleDeg(pts[24], pts[12], pts[14]),
    };
    const armVisL = chainOk(11, 13, 15);
    const armVisR = chainOk(12, 14, 16);
    if (this.exercise === 'pushup') {
      // Ignore invisible side-of-frame limbs and mirror the visible arm's
      // angles so rep gates / metrics stay finite in side-on framing.
      if (!armVisL) angles.leftElbow = NaN;
      if (!armVisR) angles.rightElbow = NaN;
      if (!(armVisL && visOk(23) && visOk(11) && visOk(13))) angles.leftShoulder = NaN;
      if (!(armVisR && visOk(24) && visOk(12) && visOk(14))) angles.rightShoulder = NaN;
      if (!Number.isFinite(angles.leftElbow) && Number.isFinite(angles.rightElbow)) angles.leftElbow = angles.rightElbow;
      if (!Number.isFinite(angles.rightElbow) && Number.isFinite(angles.leftElbow)) angles.rightElbow = angles.leftElbow;
      if (!Number.isFinite(angles.leftShoulder) && Number.isFinite(angles.rightShoulder)) angles.leftShoulder = angles.rightShoulder;
      if (!Number.isFinite(angles.rightShoulder) && Number.isFinite(angles.leftShoulder)) angles.rightShoulder = angles.leftShoulder;
    }
    // Positive when wrists are above shoulders in image coordinates
    // (image y grows downward); used to reject non-exercise movement.
    const wristAbove =
      ((pts[11].y - pts[15].y) + (pts[12].y - pts[16].y)) / 2;
    this.lastAngles = angles;

    // 4) Movement coordinate
    //    Push-up: use elbow angle with inverted sign so straight (high angle)
    //    is the low point and bent (low angle) is the peak. A rep is then
    //    straight -> bent -> straight, counted when the elbow returns straight.
    //    Other exercises: reach = mean shoulder<->wrist distance / torso.
    let phase = null;
    if (this.exercise === 'pushup') {
      const eL = angles.leftElbow, eR = angles.rightElbow;
      const elbowAvg = Number.isFinite(eL) && Number.isFinite(eR)
        ? (eL + eR) / 2 : Number.isFinite(eL) ? eL : eR;
      if (Number.isFinite(elbowAvg)) {
        phase = -clamp(elbowAvg / 180, 0, 1);
        this.lastPhase = phase;
      }
    } else if (torso) {
      const reachL = dist2D(pts[11], pts[15]) / torso;
      const reachR = dist2D(pts[12], pts[16]) / torso;
      const reach = (reachL + reachR) / 2;
      phase = EXERCISES[this.exercise].polarity * reach;
      this.lastPhase = phase;
    }

    // 5) Causal derivatives of phase (for jerk/control-loss)
    let jerkValue = 0;
    if (phase !== null) {
      if (this.prevPhase === null) {
        this.vel = 0;
        this.acc = 0;
        this.jerk = 0;
      } else {
        const rawVel = (phase - this.prevPhase) / dtClamped;
        this.vel = this.velSmoother.update(rawVel, dtClamped);
        const rawAcc = (this.vel - (this._prevVel ?? this.vel)) / dtClamped;
        this.acc = this.accSmoother.update(rawAcc, dtClamped);
        const rawJerk = (this.acc - (this._prevAcc ?? this.acc)) / dtClamped;
        this.jerk = this.jerkSmoother.update(rawJerk, dtClamped);
      }
      this._prevVel = this.vel;
      this._prevAcc = this.acc;
      this.prevPhase = phase;
      jerkValue = this.jerk;
    }

    // 6) Online rep detection
    let completedRep = null;
    if (this.active && phase !== null) {
      const idx = this.samples.length;
      this.samples.push({ t, phase, jerk: jerkValue, angles, wristAbove });
      completedRep = this._updateRepState(t, idx, phase, angles, jerkValue);
    }

    return {
      hasPose: true,
      active: this.active,
      status: this.status,
      message: this.message,
      repCount: this.reps.length,
      baselineProgress: Math.min(this.reps.length, this.config.baselineReps),
      baselineReady: !!this.baseline,
      lastRep: this.lastRep,
      indicators: this.lastIndicators,
      repCompleted: completedRep,
      angles,
      phase,
      torso,
      state: this.state,
      landmarks: correctedLandmarks,
    };
  }

  _swingThreshold() {
    if (this.lastAmplitude && this.lastAmplitude > 0) {
      return clamp(
        this.config.swingFraction * this.lastAmplitude,
        this.config.minSwingThreshold,
        this.config.maxSwingThreshold,
      );
    }
    return this.config.initialSwing;
  }

  _reverseThreshold(amplitude) {
    return clamp(
      this.config.swingFraction * amplitude,
      this.config.minSwingThreshold,
      this.config.maxSwingThreshold,
    );
  }

  _updateRepState(t, idx, phase, angles, jerkValue) {
    const swing = this._swingThreshold();

    if (this.state === null) {
      // Wait for the bottom of the movement to settle.
      this.state = 'ground';
      this.runningBottom = { idx, t, phase };
      return null;
    }

    if (this.state === 'ground') {
      if (!this.runningBottom || phase < this.runningBottom.phase) {
        this.runningBottom = { idx, t, phase };
      }
      if (phase - this.runningBottom.phase >= swing) {
        // Start of a new repetition cycle.
        this.cycleStart = { ...this.runningBottom };
        this.top = { idx, t, phase };
        this.state = 'up';
      }
      return null;
    }

    if (this.state === 'up') {
      if (phase > this.top.phase) {
        this.top = { idx, t, phase };
      }
      const amp = this.top.phase - this.cycleStart.phase;
      const rev = this._reverseThreshold(amp);
      if (
        amp >= this.config.minAmplitude &&
        t - this.top.t >= 0.04 &&
        phase <= this.top.phase - rev &&
        this.top.t - this.cycleStart.t >= this.config.minUpDurationS
      ) {
        this.state = 'down';
        this.valley = { idx, t, phase };
        this.valleySignificantT = t;
        this.valleySignificantPhase = phase;
      }
      return null;
    }

    // state === 'down'
    const amp = this.top.phase - this.cycleStart.phase;
    const rev = this._reverseThreshold(amp);
    if (this.exercise === 'pushup') {
      const eL = angles.leftElbow, eR = angles.rightElbow;
      const elbowNow = Number.isFinite(eL) && Number.isFinite(eR)
        ? (eL + eR) / 2 : Number.isFinite(eL) ? eL : eR;
      if (Number.isFinite(elbowNow) && elbowNow >= this.config.pushupStraightDeg) {
        const bottom = { idx, t, phase };
        const duration = t - this.cycleStart.t;
        const valid = duration >= this.config.minRepDurationS &&
          amp >= this.config.minAmplitude &&
          this._validRepCycle(this.cycleStart, this.top, bottom);
        if (valid) {
          const rep = this._completeRep(this.cycleStart, this.top, bottom);
          this.lastAmplitude = amp;
          this.state = 'ground';
          this.runningBottom = bottom;
          this.cycleStart = null;
          this.top = null;
          this.valley = null;
          return rep;
        }
        this.state = 'ground';
        this.runningBottom = bottom;
        this.cycleStart = null;
        this.top = null;
        this.valley = null;
        return null;
      }
    }
    if (phase < this.valley.phase) {
      this.valley = { idx, t, phase };
      // Only reset the "settled at bottom" timer when the descent makes a
      // meaningful new low, so small landmark jitter doesn't keep deferring
      // the count while the user is resting at the bottom.
      const meaningfulDrop = Math.max(0.008, 0.15 * rev);
      if (this.valleySignificantPhase - phase >= meaningfulDrop) {
        this.valleySignificantPhase = phase;
        this.valleySignificantT = t;
      }
    }
    const rise = phase - this.valley.phase;
    // Normally the next ascent confirms the bottom. If the user lowers the
    // weight and pauses at the bottom, also confirm after a short settled
    // dwell near the start position (so the rep is counted without waiting
    // for the next repetition to begin).
    const belowTopEnough = phase <= this.top.phase - 0.55 * amp;
    const nearStartBottom = phase <= this.cycleStart.phase + 0.45 * amp;
    const settledAtBottom = (t - this.valleySignificantT >= this.config.bottomSettleS) &&
      belowTopEnough && nearStartBottom && rise <= rev * 0.75;
    if (rise < rev && !settledAtBottom) return null;

    const duration = this.valley.t - this.cycleStart.t;
    const valid =
      duration >= this.config.minRepDurationS &&
      amp >= this.config.minAmplitude &&
      this.top.t > this.cycleStart.t &&
      this._validRepCycle(this.cycleStart, this.top, this.valley);

    const bottom = { ...this.valley };
    if (!valid) {
      this.state = 'ground';
      this.runningBottom = bottom;
      this.cycleStart = null;
      this.top = null;
      this.valley = null;
      return null;
    }

    const rep = this._completeRep(this.cycleStart, this.top, bottom);
    this.lastAmplitude = amp;
    // Return to the 'ground' waiting state: while the user stays at the bottom
    // (or pauses before the next rep) the running bottom keeps updating, so a
    // rest pause is not billed into the next rep's duration/velocity.
    this.state = 'ground';
    this.runningBottom = bottom;
    this.cycleStart = null;
    this.top = null;
    this.valley = null;
    return rep;
  }

  _validRepCycle(cycleStart, top, bottom) {
    const b = this.samples[cycleStart.idx];
    const tp = this.samples[top.idx];
    if (!b || !tp) return false;
    const bottomElbow = (b.angles.leftElbow + b.angles.rightElbow) / 2;
    const topElbow = (tp.angles.leftElbow + tp.angles.rightElbow) / 2;
    if (!Number.isFinite(bottomElbow) || !Number.isFinite(topElbow)) return false;
    if (this.exercise === 'pullup') {
      // Hang: arms extended overhead; top: elbows flexed.
      if (!(b.wristAbove > -0.01)) return false; // hands not above shoulders
      if (bottomElbow < 115) return false;
      if (!(bottomElbow - topElbow >= 15)) return false;
      if (!(tp.wristAbove > -0.05)) return false;
    } else if (this.exercise === 'shoulder_press') {
      // Bottom: elbows flexed near shoulder level (wrists may be at/below
      // shoulder height); top: arms extended overhead.
      if (!(tp.wristAbove > -0.01)) return false;
      if (topElbow < 130) return false;
      if (!(topElbow - bottomElbow >= 15)) return false;
    } else if (this.exercise === 'pushup') {
      // Push-up: straight (~180) -> bent -> straight.
      // cycleStart = straight start, top = bent bottom, bottom = straight end.
      const cfg = this.config;
      const end = bottom ? this.samples[bottom.idx] : null;
      let endElbow = NaN;
      if (end) {
        const eL = end.angles.leftElbow, eR = end.angles.rightElbow;
        endElbow = Number.isFinite(eL) && Number.isFinite(eR)
          ? (eL + eR) / 2 : Number.isFinite(eL) ? eL : eR;
      }
      if (!(bottomElbow >= cfg.pushupStraightDeg)) return false;
      if (!(endElbow >= cfg.pushupStraightDeg)) return false;
      if (!(topElbow <= cfg.pushupBentDeg)) return false;
      if (!(bottomElbow - topElbow >= cfg.pushupMinBendDeg)) return false;
    }
    // Reject very small/partial gestures that are not a full repetition.
    const seg = this.samples.slice(cycleStart.idx, bottom.idx + 1);
    let romSum = 0;
    for (const key of ANGLE_KEYS) {
      let lo = Infinity, hi = -Infinity;
      for (const sm of seg) {
        const v = sm.angles[key];
        if (!Number.isFinite(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (Number.isFinite(lo) && Number.isFinite(hi)) romSum += hi - lo;
    }
    return romSum / ANGLE_KEYS.length >= 25;
  }

  _completeRep(cycleStart, top, bottom) {
    const seg = this.samples.slice(cycleStart.idx, bottom.idx + 1);
    const rom = {};
    for (const key of ANGLE_KEYS) {
      const vals = seg.map((s) => s.angles[key]).filter(Number.isFinite);
      const lo = vals.length ? Math.min(...vals) : NaN;
      const hi = vals.length ? Math.max(...vals) : NaN;
      rom[key] = hi - lo;
    }
    const romMean = mean(ANGLE_KEYS.map((k) => rom[k]));
    const asymmetryDeg =
      (Math.abs(rom.leftElbow - rom.rightElbow) +
        Math.abs(rom.leftShoulder - rom.rightShoulder)) /
      2;
    const duration = bottom.t - cycleStart.t;
    let velocity;
    if (this.exercise === 'pushup') {
      // Extension speed from bent (top) back to straight (bottom), degrees/s /180.
      const bentS = this.samples[top.idx].angles;
      const endS = this.samples[bottom.idx].angles;
      const avgE = (a) => {
        const l = a.leftElbow, r = a.rightElbow;
        return Number.isFinite(l) && Number.isFinite(r) ? (l + r) / 2 : Number.isFinite(l) ? l : r;
      };
      const e0 = avgE(bentS), e1 = avgE(endS);
      const dtExt = bottom.t - top.t;
      velocity = Number.isFinite(e0) && Number.isFinite(e1) && dtExt > 1e-3
        ? Math.max(0, (e1 - e0) / 180 / dtExt) : 0;
    } else {
      velocity = (top.phase - cycleStart.phase) / Math.max(top.t - cycleStart.t, 1e-3);
    }
    const jerkStd = std(seg.map((s) => s.jerk));
    const repNumber = this.reps.length + 1;

    const rep = {
      rep: repNumber,
      startTime: cycleStart.t,
      endTime: bottom.t,
      topTime: top.t,
      duration,
      velocity,
      romMean,
      rom: { ...rom },
      jerkStd,
      asymmetryDeg,
      isBaseline: false,
      flags: [],
      flagCount: 0,
      highRisk: false,
      severe: false,
      safetyScore: 0,
      baselineReady: false,
      indicators: null,
    };

    const cfg = this.config;
    if (repNumber <= cfg.baselineReps) {
      rep.isBaseline = true;
      this.baselineRaw.push(rep);
      this.reps.push(rep);
      this._lastCompleted = rep;
      if (this.baselineRaw.length >= cfg.baselineReps) {
        this._setBaseline();
        this.status = 'safe';
        this.message = 'Baseline ready — monitoring your form.';
      } else {
        this.status = 'calibrating';
        this.message = `Calibrating baseline — complete 3 normal reps (${this.baselineRaw.length}/3).`;
      }
      this.lastRep = this._publicRep(rep);
      this.repJustCompleted = rep;
      return rep;
    }

    // Assess against baseline
    const b = this.baseline;
    if (rep.velocity > this.referenceVelocity) {
      this.referenceVelocity = rep.velocity;
    }
    const ratios = {
      velocity: this.referenceVelocity > 0 ? rep.velocity / this.referenceVelocity : 1,
      rom: b.rom > 0 ? rep.romMean / b.rom : 1,
      duration: b.duration > 0 ? rep.duration / b.duration : 1,
      jerk: b.jerk > 1e-4 ? rep.jerkStd / b.jerk : 1,
    };
    const t = cfg.thresholds;
    const flags = {
      velocityLoss: 1 - ratios.velocity >= t.velocityLoss,
      romLoss: 1 - ratios.rom >= t.romLoss,
      durationRise: ratios.duration - 1 >= t.durationRise,
      jerkRise: ratios.jerk - 1 >= t.jerkRise,
    };
    const flagList = Object.entries(flags).filter(([, v]) => v).map(([k]) => k);
    const severe = 1 - ratios.rom >= t.severeRomLoss;
    const highRisk = flagList.length >= t.highRiskFlags;

    const progress = {
      velocityLoss: clamp((1 - ratios.velocity) / t.velocityLoss, 0, 1),
      romLoss: clamp((1 - ratios.rom) / t.romLoss, 0, 1),
      durationRise: clamp((ratios.duration - 1) / t.durationRise, 0, 1),
      jerkRise: clamp((ratios.jerk - 1) / t.jerkRise, 0, 1),
    };
    const safetyScore = Math.round(mean(Object.values(progress)) * 100);

    rep.ratios = ratios;
    rep.flags = flagList;
    rep.flagDetails = flags;
    rep.flagCount = flagList.length;
    rep.highRisk = highRisk;
    rep.severe = severe;
    rep.safetyScore = safetyScore;
    rep.baselineReady = true;
    rep.indicators = {
      velocityLossPct: (1 - ratios.velocity) * 100,
      velocityLossThresholdPct: t.velocityLoss * 100,
      romLossPct: (1 - ratios.rom) * 100,
      romLossThresholdPct: t.romLoss * 100,
      durationRisePct: (ratios.duration - 1) * 100,
      durationRiseThresholdPct: t.durationRise * 100,
      jerkRisePct: (ratios.jerk - 1) * 100,
      jerkRiseThresholdPct: t.jerkRise * 100,
      progress,
      flags,
      flagCount: flagList.length,
      highRisk,
      severe,
    };
    this.lastIndicators = rep.indicators;

    if (!this.stopLatched) {
      if (severe) {
        this._latchStop(repNumber, 'severe_rom', repNumber);
      } else if (highRisk && this.prevHighRisk && cfg.consecutiveHighRiskReps <= 2) {
        const onsetRep = this.reps[this.reps.length - 1]?.rep ?? repNumber - 1;
        this._latchStop(repNumber, 'sustained_degradation', onsetRep);
      } else if (highRisk) {
        this.status = 'caution';
        this.message =
          'Caution — multiple warning signs on this rep. One more degraded rep will trigger STOP.';
      } else if (flagList.length >= 1) {
        this.status = 'caution';
        this.message =
          `Caution — ${this._flagLabels(flagList)}. Keep form strict; stop if it worsens.`;
      } else {
        this.status = 'safe';
        this.message = 'Safe — form within baseline.';
      }
    }
    this.prevHighRisk = highRisk;
    rep.statusAfter = this.status;
    this.reps.push(rep);
    this.lastRep = this._publicRep(rep);
    this.repJustCompleted = rep;
    return rep;
  }

  _setBaseline() {
    const reps = this.baselineRaw.slice(0, this.config.baselineReps);
    this.baseline = {
      rom: median(reps.map((r) => r.romMean)),
      duration: median(reps.map((r) => r.duration)),
      jerk: median(reps.map((r) => r.jerkStd)),
      asymmetry: median(reps.map((r) => r.asymmetryDeg)),
      velocity: Math.max(...reps.map((r) => r.velocity)),
    };
    this.referenceVelocity = this.baseline.velocity;
    this.baselineReady = true;
  }

  _latchStop(repNumber, reason, onsetRep) {
    this.stopLatched = true;
    this.status = 'stop';
    this.stopInfo = { reason, rep: repNumber, onsetRep };
    if (reason === 'severe_rom') {
      this.message =
        `STOP — severe form failure (range of motion dropped sharply) at rep ${repNumber}. End the set and rest.`;
    } else {
      this.message =
        `STOP — fatigue reached at rep ${onsetRep}. Movement degraded on 2 consecutive reps; continuing raises injury risk.`;
    }
  }

  _flagLabels(flags) {
    const map = {
      velocityLoss: 'slower reps',
      romLoss: 'shrinking range of motion',
      durationRise: 'grinding tempo',
      jerkRise: 'loss of control / jerky reps',
    };
    return flags.map((f) => map[f] || f).join(', ');
  }

  _publicRep(rep) {
    return { ...rep };
  }
}

export { clamp, mean, median, std };
