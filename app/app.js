import { FilesetResolver, PoseLandmarker } from './vendor/mediapipe/vision_bundle.mjs';
import { LiveAnalyzer, EXERCISES, FATIGUE_TEXT, DEFAULT_CONFIG } from './pipeline.js';

const $ = (id) => document.getElementById(id);
const APP_VERSION = 'v13';

const POSE_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10], [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [18, 20],
  [11, 23], [12, 24], [23, 24], [23, 25], [24, 26],
  [25, 27], [27, 29], [27, 31], [29, 31],
  [26, 28], [28, 30], [28, 32], [30, 32],
];

const METRIC_UI = {
  velocity: { val: 'val-velocity', fill: 'fill-velocity', flag: 'velocityLoss', pct: 'velocityLossPct', threshold: 'velocityLossThresholdPct' },
  rom: { val: 'val-rom', fill: 'fill-rom', flag: 'romLoss', pct: 'romLossPct', threshold: 'romLossThresholdPct' },
  duration: { val: 'val-duration', fill: 'fill-duration', flag: 'durationRise', pct: 'durationRisePct', threshold: 'durationRiseThresholdPct' },
  jerk: { val: 'val-jerk', fill: 'fill-jerk', flag: 'jerkRise', pct: 'jerkRisePct', threshold: 'jerkRiseThresholdPct' },
};

const STATUS_TITLES = {
  idle: 'READY',
  calibrating: 'CALIBRATING',
  safe: 'SAFE',
  caution: 'CAUTION',
  stop: 'STOP',
};

const state = {
  exercise: 'pullup',
  mode: 'idle',            // idle | camera | file
  facingMode: 'environment',
  mirrored: false,
  fit: 'cover',
  stream: null,
  fileUrl: null,
  fileName: '',
  poseLandmarker: null,
  modelPromise: null,
  analyzer: new LiveAnalyzer({ exercise: 'pullup' }),
  latestLandmarks: null,
  lastVideoTime: -1,
  lastPoseOk: false,
  prevStatus: 'idle',
  lastIndicators: null,
  lastRenderedKey: '',
  lastFpsTime: 0,
  frameCount: 0,
  fps: 0,
  soundOn: true,
  audioCtx: null,
  lastTimestamp: 0,
  toastTimer: null,
  homeBusy: false,
  cameraPermissionStatus: null,
  lastCameraPermission: 'unsupported',
  inAppBrowser: false,
};

const els = {
  app: $('app'),
  video: $('video'),
  overlay: $('overlay'),
  stage: $('stage'),
  stageHint: $('stageHint'),
  alertBanner: $('alertBanner'),
  alertTitle: $('alertTitle'),
  alertText: $('alertText'),
  loadingOverlay: $('loadingOverlay'),
  loadingText: $('loadingText'),
  trackStatus: $('trackStatus'),
  trackText: $('trackText'),
  soundBtn: $('soundBtn'),
  homeBtn: $('homeBtn'),
  statusBadge: $('statusBadge'),
  statusTitle: $('statusTitle'),
  statusMessage: $('statusMessage'),
  exerciseLabel: $('exerciseLabel'),
  sourceLabel: $('sourceLabel'),
  repCount: $('repCount'),
  baselineLabel: $('baselineLabel'),
  baselineHint: $('baselineHint'),
  baselineFill: $('baselineFill'),
  primaryBtn: $('primaryBtn'),
  flipBtn: $('flipBtn'),
  playPauseBtn: $('playPauseBtn'),
  restartVideoBtn: $('restartVideoBtn'),
  newVideoBtn: $('newVideoBtn'),
  startScreen: $('startScreen'),
  exerciseSelect: $('exerciseSelect'),
  exerciseCue: $('exerciseCue'),
  startCameraBtn: $('startCameraBtn'),
  chooseVideoBtn: $('chooseVideoBtn'),
  fileInput: $('fileInput'),
  definitionText: $('definitionText'),
  disclaimerText: $('disclaimerText'),
  installHint: $('installHint'),
  toast: $('toast'),
  cameraPermNotice: $('cameraPermNotice'),
  permNoticeText: $('permNoticeText'),
  permHelpBtn: $('permHelpBtn'),
  permModal: $('permModal'),
  permTitle: $('permTitle'),
  permSummary: $('permSummary'),
  permSteps: $('permSteps'),
  permNote: $('permNote'),
  permRetryBtn: $('permRetryBtn'),
  permCloseBtn: $('permCloseBtn'),
};

// ---------------------------------------------------------------------------
// Small UI helpers
// ---------------------------------------------------------------------------

function showToast(message, ms = 2800) {
  els.toast.textContent = message;
  els.toast.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, ms);
}

function showLoading(show, text = 'Loading on-device pose model…') {
  els.loadingText.textContent = text;
  els.loadingOverlay.hidden = !show;
}

function setTracking(stateName, text) {
  els.trackStatus.dataset.state = stateName;
  els.trackText.textContent = text;
}

function updateExerciseUi() {
  const ex = EXERCISES[state.exercise];
  els.exerciseLabel.textContent = ex.label;
  els.exerciseCue.textContent = ex.cue;
  state.analyzer.setExercise(state.exercise);
  for (const btn of els.exerciseSelect.querySelectorAll('button')) {
    const active = btn.dataset.ex === state.exercise;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  }
}

function updateControlsVisibility() {
  const camera = state.mode === 'camera';
  const file = state.mode === 'file';
  els.primaryBtn.hidden = !camera;
  els.flipBtn.hidden = !camera;
  els.playPauseBtn.hidden = !file;
  els.restartVideoBtn.hidden = !file;
  els.newVideoBtn.hidden = !file;
  els.soundBtn.hidden = state.mode === 'idle';
  els.homeBtn.hidden = state.mode === 'idle';
  updatePrimaryLabel();
}

function updatePrimaryLabel() {
  if (state.mode !== 'camera') return;
  els.primaryBtn.textContent = state.analyzer.active ? 'New Set' : 'Start Set';
}

function updatePlayPauseLabel() {
  if (state.mode !== 'file') return;
  if (els.video.ended) els.playPauseBtn.textContent = 'Replay';
  else els.playPauseBtn.textContent = els.video.paused ? 'Play' : 'Pause';
}

function updateSoundButton() {
  els.soundBtn.classList.toggle('off', !state.soundOn);
  els.soundBtn.setAttribute('aria-pressed', state.soundOn ? 'true' : 'false');
}

// ---------------------------------------------------------------------------
// Audio / haptic alerts
// ---------------------------------------------------------------------------

function ensureAudio() {
  if (!state.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (Ctx) state.audioCtx = new Ctx();
  }
  if (state.audioCtx && state.audioCtx.state === 'suspended') {
    state.audioCtx.resume().catch(() => {});
  }
}

function beep(freq, duration, delay = 0, gainValue = 0.12) {
  if (!state.soundOn || !state.audioCtx) return;
  try {
    const ctx = state.audioCtx;
    const start = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, start);
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(gainValue, start + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
    osc.connect(gain).connect(ctx.destination);
    osc.start(start);
    osc.stop(start + duration + 0.03);
  } catch (_) { /* audio is optional */ }
}

function alertFeedback(status, prevStatus) {
  if (status === prevStatus) return;
  if (status === 'stop') {
    if (navigator.vibrate) {
      try { navigator.vibrate([320, 110, 320, 110, 600]); } catch (_) {}
    }
    beep(880, 0.16, 0);
    beep(660, 0.16, 0.22);
    beep(880, 0.32, 0.44, 0.16);
  } else if (status === 'caution' && prevStatus !== 'stop') {
    if (navigator.vibrate) {
      try { navigator.vibrate(120); } catch (_) {}
    }
    beep(540, 0.12, 0, 0.08);
  }
}

// ---------------------------------------------------------------------------
// Alert banner
// ---------------------------------------------------------------------------

function hideAlert() {
  els.alertBanner.hidden = true;
}

function showAlert(status, message) {
  if (status === 'stop') {
    els.alertBanner.hidden = false;
    els.alertBanner.dataset.level = 'stop';
    els.alertTitle.textContent = 'STOP — FATIGUE REACHED';
    els.alertText.textContent = message;
  } else if (status === 'caution') {
    els.alertBanner.hidden = false;
    els.alertBanner.dataset.level = 'caution';
    els.alertTitle.textContent = 'CAUTION — WATCH YOUR FORM';
    els.alertText.textContent = message;
  } else {
    hideAlert();
  }
}

// ---------------------------------------------------------------------------
// Rendering analyzer snapshot
// ---------------------------------------------------------------------------

function resetSetUi() {
  state.lastIndicators = null;
  state.prevStatus = 'idle';
  hideAlert();
  renderIndicators(null);
  els.repCount.textContent = '0';
  els.baselineLabel.textContent = 'Baseline 0/3 reps';
  els.baselineHint.textContent = 'first 3 reps calibrate you';
  els.baselineFill.style.width = '0%';
  updatePrimaryLabel();
}

function renderIndicators(indicators) {
  for (const [key, cfg] of Object.entries(METRIC_UI)) {
    const card = els.app.querySelector(`.metric[data-metric="${key}"]`);
    const valEl = $(cfg.val);
    const fillEl = $(cfg.fill);
    if (!indicators) {
      valEl.textContent = '—';
      fillEl.style.width = '0%';
      card.dataset.level = 'idle';
      continue;
    }
    const pct = indicators[cfg.pct];
    const threshold = indicators[cfg.threshold];
    const progress = indicators.progress[key];
    const flagged = !!indicators.flags[cfg.flag];
    valEl.textContent = `${Math.round(pct)}% / ${Math.round(threshold)}%`;
    if (flagged) {
      fillEl.style.width = '100%';
      card.dataset.level = 'triggered';
    } else {
      const width = Math.min(100, Math.max(0, (progress / 1.3) * 100));
      fillEl.style.width = `${width.toFixed(1)}%`;
      card.dataset.level = progress >= 0.72 ? 'near' : 'idle';
    }
  }
}

function renderSnapshot(snap) {
  const isCameraIdle = state.mode === 'camera' && !state.analyzer.active;
  const status = snap.status || 'idle';

  // Status badge
  els.statusBadge.dataset.level = status;
  els.statusTitle.textContent = STATUS_TITLES[status] || 'READY';

  // Message
  let message = snap.message || '';
  if (isCameraIdle) {
    message = state.lastPoseOk
      ? 'At the start position, tap Start Set. Complete 3 normal reps to calibrate.'
      : 'Step fully into frame so your shoulders, elbows, wrists and hips are visible.';
  } else if (state.mode === 'file' && els.video.ended && status !== 'stop') {
    message = `${message} Video finished.`;
  }
  els.statusMessage.textContent = message;
  els.statusMessage.dataset.level = status;

  // Reps + baseline
  els.repCount.textContent = String(snap.repCount ?? 0);
  const baselineReps = state.analyzer.config.baselineReps || 3;
  const progress = Math.min(baselineReps, snap.baselineProgress ?? 0);
  if (snap.baselineReady) {
    els.baselineLabel.textContent = 'Baseline ready';
    els.baselineHint.textContent = 'monitoring against your form';
    els.baselineFill.style.width = '100%';
  } else {
    els.baselineLabel.textContent = `Baseline ${progress}/${baselineReps} reps`;
    els.baselineHint.textContent = 'first reps calibrate you';
    els.baselineFill.style.width = `${(progress / baselineReps) * 100}%`;
  }

  // Indicators (keep last evaluated rep's indicators until next rep completes)
  if (snap.indicators) state.lastIndicators = snap.indicators;
  renderIndicators(state.lastIndicators);

  // Alert banner / feedback
  if (status !== state.prevStatus) {
    alertFeedback(status, state.prevStatus);
    state.prevStatus = status;
  }
  if (status === 'stop' || status === 'caution') {
    showAlert(status, message);
  } else {
    hideAlert();
  }

  const fileEnded = state.mode === 'file' && els.video.ended;
  updatePlayPauseLabel();
  updatePrimaryLabel();
  if (fileEnded) els.playPauseBtn.textContent = 'Replay';
}

function snapshotFromAnalyzer() {
  const a = state.analyzer;
  return {
    hasPose: state.lastPoseOk,
    active: a.active,
    status: a.status,
    message: a.message,
    repCount: a.reps.length,
    baselineProgress: Math.min(a.reps.length, a.config.baselineReps),
    baselineReady: !!a.baseline,
    lastRep: a.lastRep,
    indicators: a.lastIndicators,
    repCompleted: null,
  };
}

function refreshSnapshot(force = false) {
  const snap = snapshotFromAnalyzer();
  const key = [
    snap.status,
    snap.repCount,
    snap.baselineReady,
    snap.message,
    state.lastPoseOk,
    els.video.ended,
  ].join('|');
  if (force || key !== state.lastRenderedKey) {
    state.lastRenderedKey = key;
    renderSnapshot(snap);
  }
}

// ---------------------------------------------------------------------------
// Pose model + overlay
// ---------------------------------------------------------------------------

async function ensurePoseLandmarker() {
  if (state.poseLandmarker) return state.poseLandmarker;
  if (state.modelPromise) return state.modelPromise;
  state.modelPromise = (async () => {
    showLoading(true, 'Loading on-device pose model…');
    const fileset = await FilesetResolver.forVisionTasks('./vendor/mediapipe/wasm');
    const options = (delegate) => ({
      baseOptions: {
        modelAssetPath: './models/pose_landmarker_lite.task',
        delegate,
      },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    try {
      state.poseLandmarker = await PoseLandmarker.createFromOptions(fileset, options('GPU'));
    } catch (gpuError) {
      console.warn('GPU delegate failed, falling back to CPU:', gpuError);
      state.poseLandmarker = await PoseLandmarker.createFromOptions(fileset, options('CPU'));
    }
    return state.poseLandmarker;
  })();
  try {
    return await state.modelPromise;
  } finally {
    state.modelPromise = null;
    showLoading(false);
  }
}

function resizeCanvas() {
  const canvas = els.overlay;
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

function drawOverlay() {
  const canvas = els.overlay;
  const ctx = canvas.getContext('2d');
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    resizeCanvas();
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  const landmarks = state.latestLandmarks;
  if (!landmarks || landmarks.length < 33) return;
  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;
  if (!vw || !vh) return;

  const scale = state.fit === 'cover'
    ? Math.max(rect.width / vw, rect.height / vh)
    : Math.min(rect.width / vw, rect.height / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const dx = (rect.width - dw) / 2;
  const dy = (rect.height - dh) / 2;
  const toPx = (p) => ({ x: dx + p.x * dw, y: dy + p.y * dh });

  const status = state.analyzer.status;
  const color = status === 'stop'
    ? '#ff5c68'
    : status === 'caution'
      ? '#ffc857'
      : status === 'safe'
        ? '#7cf7d4'
        : '#66b8ff';

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.82;
  ctx.beginPath();
  for (const [a, b] of POSE_CONNECTIONS) {
    const la = landmarks[a];
    const lb = landmarks[b];
    if (!la || !lb) continue;
    if ((la.visibility ?? 1) < 0.35 || (lb.visibility ?? 1) < 0.35) continue;
    const pa = toPx(la);
    const pb = toPx(lb);
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
  }
  ctx.stroke();

  ctx.globalAlpha = 1;
  ctx.fillStyle = color;
  for (const idx of [11, 12, 13, 14, 15, 16, 23, 24]) {
    const lm = landmarks[idx];
    if (!lm || (lm.visibility ?? 1) < 0.35) continue;
    const p = toPx(lm);
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3.4, 0, Math.PI * 2);
    ctx.fill();
  }
}

// ---------------------------------------------------------------------------
// Main frame loop
// ---------------------------------------------------------------------------

function frameLoop() {
  const video = els.video;
  if (
    state.mode !== 'idle' &&
    state.poseLandmarker &&
    video.readyState >= 2 &&
    video.videoWidth > 0 &&
    !video.ended &&
    !video.paused
  ) {
    const currentTime = video.currentTime;
    if (currentTime !== state.lastVideoTime) {
      state.lastVideoTime = currentTime;
      const timestamp = Math.max(state.lastTimestamp + 1, Math.round(performance.now()));
      state.lastTimestamp = timestamp;
      let results = null;
      try {
        results = state.poseLandmarker.detectForVideo(video, timestamp);
      } catch (err) {
        console.warn('Pose detection failed for a frame:', err);
      }
      const landmarks = results?.landmarks?.[0] || null;
      const aspect = video.videoWidth / video.videoHeight;
      state.analyzer.setAspect(aspect);
      const snap = landmarks
        ? state.analyzer.processFrame(currentTime, landmarks)
        : state.analyzer.processFrame(currentTime, null);
      state.latestLandmarks = snap.hasPose
        ? (snap.landmarks || landmarks)
        : null;

      const poseOk = !!snap.hasPose;
      if (poseOk !== state.lastPoseOk) {
        state.lastPoseOk = poseOk;
        els.stageHint.classList.toggle('dim', poseOk);
      }
      setTracking(poseOk ? 'ok' : 'warn', poseOk ? 'Tracking' : 'No pose');
      state.frameCount += 1;
      if (timestamp - state.lastFpsTime >= 1000) {
        state.fps = Math.round((state.frameCount * 1000) / (timestamp - state.lastFpsTime));
        state.frameCount = 0;
        state.lastFpsTime = timestamp;
      }

      if (snap.repCompleted) {
        state.lastRenderedKey = '';
      }
      refreshSnapshot();
      drawOverlay();
    }
  }
  requestAnimationFrame(frameLoop);
}

// ---------------------------------------------------------------------------
// Camera mode
// ---------------------------------------------------------------------------

function applyFit(fit) {
  state.fit = fit;
  els.stage.classList.toggle('fit-contain', fit === 'contain');
}

function chooseFileFit() {
  const video = els.video;
  if (!video.videoWidth || !video.videoHeight) return;
  const rect = els.stage.getBoundingClientRect();
  const stageAspect = rect.width / Math.max(rect.height, 1);
  const videoAspect = video.videoWidth / video.videoHeight;
  // Landscape clips on a portrait phone look best filling the stage (cover);
  // portrait clips / matching shapes use contain so the whole body stays visible.
  applyFit(videoAspect > 1.1 && videoAspect > stageAspect ? 'cover' : 'contain');
  drawOverlay();
}

function applyMirror(mirrored) {
  state.mirrored = mirrored;
  els.stage.classList.toggle('mirror', mirrored);
}

async function stopCameraStream() {
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
    state.stream = null;
  }
  els.video.srcObject = null;
}

function isInAppBrowser() {
  const ua = navigator.userAgent || '';
  return /FBAN|FBAV|FB_IAB|Instagram|WhatsApp|Line\/|Messenger|TikTok|LinkedIn|Snapchat|MicroMessenger/i.test(ua);
}

function deviceFamily() {
  const ua = navigator.userAgent || '';
  if (/iPhone|iPad|iPod/i.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)) {
    return 'ios';
  }
  if (/Android/i.test(ua)) return 'android';
  return 'desktop';
}

async function queryCameraPermission() {
  if (!navigator.permissions?.query) return 'unsupported';
  try {
    const status = await navigator.permissions.query({ name: 'camera' });
    if (!state.cameraPermissionStatus) {
      state.cameraPermissionStatus = status;
      status.onchange = () => {
        state.lastCameraPermission = status.state || 'prompt';
        updateCameraPermissionUi();
      };
    }
    return status.state || 'prompt';
  } catch (_) {
    return 'unsupported';
  }
}

function updateCameraPermissionUi() {
  const notice = els.cameraPermNotice;
  if (state.mode === 'camera' || state.mode === 'file') {
    notice.hidden = true;
    return;
  }
  let text = '';
  if (!window.isSecureContext) {
    text = 'Camera needs an HTTPS connection to work.';
  } else if (state.inAppBrowser) {
    text = 'In-app browser detected — open this page in Chrome or Safari for camera access.';
  } else if (state.lastCameraPermission === 'denied') {
    text = 'Camera is blocked in this browser. Enable it to use live mode.';
  }
  if (!text) {
    notice.hidden = true;
    return;
  }
  els.permNoticeText.textContent = text;
  els.permHelpBtn.hidden = false;
  notice.hidden = false;
}

async function initCameraPermissionState() {
  state.inAppBrowser = isInAppBrowser();
  state.lastCameraPermission = await queryCameraPermission();
  updateCameraPermissionUi();
}

function hidePermissionModal() {
  els.permModal.hidden = true;
}

function openPermissionModal(kind) {
  const fam = deviceFamily();
  const inApp = state.inAppBrowser;
  let title = 'Enable camera access';
  let summary = '';
  let steps = [];
  let note = '';
  let showRetry = true;
  let retryLabel = 'Try Camera Again';

  if (kind === 'insecure') {
    title = 'Camera needs a secure connection';
    summary = 'Your browser only allows the camera on HTTPS pages (or localhost).';
    steps = [
      'Open the https:// GitHub Pages link for Fatigue Guard.',
      'Avoid opening the HTML file directly or over plain http.',
      'Then tap Start Live Camera again.',
    ];
    note = 'On phones, use the deployed GitHub Pages URL.';
    showRetry = false;
  } else if (kind === 'unsupported') {
    title = 'Camera not supported here';
    summary = 'This browser does not support live camera capture.';
    steps = [
      'Open Fatigue Guard in a recent version of Chrome (Android) or Safari (iPhone).',
      'If you are inside another app\'s browser, use its menu to open in Chrome/Safari.',
    ];
    showRetry = false;
  } else if (kind === 'inapp' || (inApp && kind === 'denied')) {
    title = 'Open in Chrome or Safari';
    summary = 'You are viewing Fatigue Guard inside an app\'s built-in browser, which often blocks the camera.';
    steps = [
      'Tap the ••• or ⋮ menu at the top right of this screen.',
      'Choose “Open in Chrome” or “Open in Safari” (or “Open in browser”).',
      'On the page, tap Start Live Camera and tap Allow when asked.',
    ];
    note = 'Links opened from WhatsApp, Instagram, Facebook, Messenger or Gmail can block camera prompts.';
  } else if (kind === 'denied') {
    title = 'Camera permission is blocked';
    summary = 'The browser has blocked camera access for this site. Enable it in the browser settings and try again.';
    if (fam === 'ios') {
      steps = [
        'Open the iPhone Settings app.',
        'Go to Safari → Camera and choose Allow. (On newer iOS: Settings → Apps → Safari → Camera.)',
        'Also check Settings → Privacy & Security → Camera and make sure Safari is switched on.',
        'Return to this page and tap Try Camera Again.',
      ];
      note = 'If you added Fatigue Guard to your Home Screen, allow Camera for Safari and for the Fatigue Guard app if listed.';
    } else if (fam === 'android') {
      steps = [
        'Tap the lock / settings icon to the left of the address bar.',
        'Tap Permissions → Camera → Allow.',
        'Reload this page (or tap Try Camera Again).',
      ];
      note = 'If Chrome itself is blocked: Android Settings → Apps → Chrome → Permissions → Camera → Allow.';
    } else {
      steps = [
        'Click the site controls icon (lock / mixer) to the left of the address bar.',
        'Set Camera to Allow.',
        'Click Try Camera Again.',
      ];
      note = 'If the page is embedded, open it in a normal browser tab first.';
    }
  } else if (kind === 'notfound') {
    title = 'No camera found';
    summary = 'The browser could not find an available camera.';
    steps = [
      'Check that a camera is connected and not disabled.',
      'Close other apps that might be using the camera.',
      'Tap Try Camera Again.',
    ];
  } else if (kind === 'inuse') {
    title = 'Camera is busy';
    summary = 'Another app or browser tab is currently using the camera.';
    steps = [
      'Close other apps or tabs that use the camera.',
      'Return here and tap Try Camera Again.',
    ];
  } else if (kind === 'explain') {
    title = 'Allow camera access';
    summary = 'Live mode uses your camera to track exercise form on-device. The browser may ask for permission.';
    if (fam === 'ios') {
      steps = [
        'Tap Continue to Camera.',
        'When Safari asks “Allow Camera Access”, tap Allow.',
        'If you blocked it before, check Settings → Safari → Camera.',
      ];
    } else if (fam === 'android') {
      steps = [
        'Tap Continue to Camera.',
        'When the browser prompt appears, tap “While using the app” or Allow.',
        'If blocked, tap the lock icon → Permissions → Camera → Allow.',
      ];
    } else {
      steps = [
        'Click Continue to Camera.',
        'Allow camera access in the browser prompt.',
        'If blocked, use the site controls icon in the address bar to allow Camera.',
      ];
    }
    note = 'Camera permission is required for live analysis. Video-file mode works without camera permission.';
    retryLabel = 'Continue to Camera';
  } else {
    title = 'Could not start the camera';
    summary = 'The camera did not start. Check browser permissions and that no other app is using it.';
    steps = [
      'Check camera permission for this site in your browser settings.',
      'Close other apps/tabs using the camera, then try again.',
      'If the problem persists, try Chrome or Safari.',
    ];
  }

  els.permTitle.textContent = title;
  els.permSummary.textContent = summary;
  els.permSteps.textContent = '';
  for (const step of steps) {
    const li = document.createElement('li');
    li.textContent = step;
    els.permSteps.appendChild(li);
  }
  els.permNote.textContent = note;
  els.permNote.hidden = !note;
  els.permRetryBtn.hidden = !showRetry;
  els.permRetryBtn.textContent = retryLabel;
  els.permModal.hidden = false;
}

function handleCameraFailure(err) {
  const name = err?.name || '';
  if (!window.isSecureContext) openPermissionModal('insecure');
  else if (state.inAppBrowser && ['NotAllowedError', 'PermissionDeniedError', 'SecurityError'].includes(name)) openPermissionModal('inapp');
  else if (['NotAllowedError', 'PermissionDeniedError', 'SecurityError'].includes(name)) openPermissionModal('denied');
  else if (['NotFoundError', 'DevicesNotFoundError', 'OverconstrainedError'].includes(name)) openPermissionModal('notfound');
  else if (['NotReadableError', 'TrackStartError', 'AbortError'].includes(name)) openPermissionModal('inuse');
  else openPermissionModal('generic');
  if (err?.message) console.warn('Camera failure:', name, err.message);
}

async function startCamera() {
  els.startCameraBtn.disabled = true;
  let stream = null;
  let activated = false;
  try {
    ensureAudio();
    hidePermissionModal();

    if (!window.isSecureContext) {
      updateCameraPermissionUi();
      openPermissionModal('insecure');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      updateCameraPermissionUi();
      openPermissionModal('unsupported');
      return;
    }

    const perm = await queryCameraPermission();
    state.lastCameraPermission = perm;
    if (perm === 'denied') {
      updateCameraPermissionUi();
      openPermissionModal(state.inAppBrowser ? 'inapp' : 'denied');
      return;
    }

    // IMPORTANT: call getUserMedia first, directly in the tap handler. On mobile
    // Safari/Chrome, loading the pose model before this can lose the user-gesture
    // context and the permission prompt may never appear.
    showLoading(
      true,
      perm === 'prompt' || perm === 'unsupported'
        ? 'Waiting for camera permission — tap Allow in the browser prompt…'
        : 'Starting camera…',
    );

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: state.facingMode },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30, max: 60 },
        },
      });
    } catch (firstError) {
      if (firstError?.name === 'OverconstrainedError') {
        // Retry without strong constraints on unusual camera hardware.
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
      } else {
        throw firstError;
      }
    }

    state.lastCameraPermission = 'granted';
    state.mode = 'camera';
    state.stream = stream;
    activated = true;
    if (state.fileUrl) {
      URL.revokeObjectURL(state.fileUrl);
      state.fileUrl = null;
    }
    els.startScreen.hidden = true;
    updateCameraPermissionUi();
    els.video.src = '';
    els.video.srcObject = stream;
    els.video.loop = false;
    els.video.muted = true;
    await els.video.play().catch(() => {});
    setTracking('warn', 'Starting…');
    updateControlsVisibility();

    const settings = stream.getVideoTracks()[0]?.getSettings?.() || {};
    const facing = settings.facingMode || state.facingMode;
    state.facingMode = facing;
    applyMirror(facing === 'user');
    applyFit('cover');
    els.stageHint.classList.remove('dim');

    showLoading(true, 'Loading on-device pose model…');
    await ensurePoseLandmarker();

    state.analyzer.reset();
    state.analyzer.setExercise(state.exercise);
    state.lastVideoTime = -1;
    state.latestLandmarks = null;
    state.lastPoseOk = false;
    state.lastIndicators = null;
    state.prevStatus = 'idle';
    state.lastRenderedKey = '';
    resetSetUi();
    state.sourceLabel = 'Live camera';
    els.sourceLabel.textContent = 'Live camera';
    els.sourceLabel.title = '';
    updateControlsVisibility();
    setTracking('warn', 'Finding pose');
    refreshSnapshot(true);
  } catch (err) {
    console.error(err);
    if (stream) {
      for (const track of stream.getTracks()) track.stop();
    }
    if (state.stream === stream) state.stream = null;
    if (activated) {
      state.mode = 'idle';
      els.startScreen.hidden = false;
      updateControlsVisibility();
      updateCameraPermissionUi();
    }
    handleCameraFailure(err);
  } finally {
    showLoading(false);
    els.startCameraBtn.disabled = false;
  }
}

async function restartCameraWithFacing() {
  if (state.mode !== 'camera') return;
  state.facingMode = state.facingMode === 'environment' ? 'user' : 'environment';
  await stopCameraStream();
  await startCamera();
}

function startNewSet() {
  ensureAudio();
  if (!state.analyzer.active) {
    state.analyzer.startSet(els.video.currentTime || 0);
  } else {
    state.analyzer.startSet(els.video.currentTime || 0);
  }
  state.lastIndicators = null;
  state.prevStatus = 'idle';
  state.lastRenderedKey = '';
  resetSetUi();
  refreshSnapshot(true);
}

// ---------------------------------------------------------------------------
// Video-file mode
// ---------------------------------------------------------------------------

async function waitForMetadata(video) {
  if (video.readyState >= 1) return;
  await new Promise((resolve, reject) => {
    const onLoaded = () => { cleanup(); resolve(); };
    const onError = () => { cleanup(); reject(new Error('Could not load this video file.')); };
    const cleanup = () => {
      video.removeEventListener('loadedmetadata', onLoaded);
      video.removeEventListener('error', onError);
    };
    video.addEventListener('loadedmetadata', onLoaded);
    video.addEventListener('error', onError);
  });
}

async function loadVideoFile(file) {
  if (!file) return;
  els.chooseVideoBtn.disabled = true;
  try {
    ensureAudio();
    await ensurePoseLandmarker();
    await stopCameraStream();

    if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
    state.fileUrl = URL.createObjectURL(file);
    state.fileName = file.name;
    state.mode = 'file';
    els.startScreen.hidden = true;

    const video = els.video;
    video.pause();
    video.removeAttribute('srcObject');
    video.srcObject = null;
    video.src = state.fileUrl;
    video.loop = false;
    video.muted = true;
    video.playsInline = true;
    video.load();
    await waitForMetadata(video);

    applyMirror(false);
    chooseFileFit();
    els.stageHint.classList.remove('dim');
    state.sourceLabel = file.name;
    els.sourceLabel.textContent = file.name.length > 28 ? `${file.name.slice(0, 25)}…` : file.name;
    els.sourceLabel.title = file.name;
    state.lastPoseOk = false;
    state.lastIndicators = null;
    state.prevStatus = 'idle';
    state.lastRenderedKey = '';
    state.latestLandmarks = null;
    state.lastVideoTime = -1;

    state.analyzer.reset();
    state.analyzer.setExercise(state.exercise);
    state.analyzer.setAspect((video.videoWidth || 1280) / (video.videoHeight || 720));
    resetSetUi();
    updateControlsVisibility();
    setTracking('warn', 'Finding pose');

    await startVideoPlayback(true);
  } catch (err) {
    console.error(err);
    showToast(err?.message || 'Could not load this video.', 4200);
    if (!state.stream && state.mode !== 'file') {
      els.startScreen.hidden = false;
    }
  } finally {
    els.chooseVideoBtn.disabled = false;
    els.fileInput.value = '';
  }
}

async function startVideoPlayback(freshSet) {
  const video = els.video;
  if (freshSet) {
    state.lastVideoTime = -1;
    state.latestLandmarks = null;
    state.lastPoseOk = false;
    state.prevStatus = 'idle';
    state.lastRenderedKey = '';
    state.analyzer.startSet(0);
    resetSetUi();
    refreshSnapshot(true);
  }
  try {
    await video.play();
  } catch (err) {
    console.warn('Autoplay blocked', err);
    showToast('Tap Play to start analyzing the video.');
  }
  updatePlayPauseLabel();
}

async function togglePlayPause() {
  if (state.mode !== 'file') return;
  ensureAudio();
  const video = els.video;
  if (video.ended) {
    await restartVideo();
    return;
  }
  if (video.paused) {
    await video.play().catch(() => {});
  } else {
    video.pause();
  }
  updatePlayPauseLabel();
}

async function restartVideo() {
  if (state.mode !== 'file') return;
  const video = els.video;
  video.pause();
  if (video.currentTime > 0.02) {
    await new Promise((resolve) => {
      const onSeek = () => { video.removeEventListener('seeked', onSeek); resolve(); };
      video.addEventListener('seeked', onSeek);
      video.currentTime = 0;
    });
  }
  state.analyzer.reset();
  state.analyzer.setExercise(state.exercise);
  state.analyzer.setAspect((video.videoWidth || 1280) / (video.videoHeight || 720));
  await startVideoPlayback(true);
}

async function chooseAnotherVideo() {
  els.video.pause();
  els.fileInput.value = '';
  els.fileInput.click();
}

// ---------------------------------------------------------------------------
// Home / teardown
// ---------------------------------------------------------------------------

function exitToHome() {
  if (state.homeBusy) return;
  state.homeBusy = true;
  try {
    els.video.pause();
    stopCameraStream();
    if (state.fileUrl) {
      URL.revokeObjectURL(state.fileUrl);
      state.fileUrl = null;
    }
    els.video.removeAttribute('src');
    els.video.load();
    state.mode = 'idle';
    state.latestLandmarks = null;
    state.lastPoseOk = false;
    state.lastIndicators = null;
    state.prevStatus = 'idle';
    state.lastRenderedKey = '';
    state.lastVideoTime = -1;
    state.analyzer.reset();
    state.analyzer.setExercise(state.exercise);
    resetSetUi();
    hideAlert();
    updateControlsVisibility();
    setTracking('off', 'Camera off');
    els.stageHint.classList.remove('dim');
    els.startScreen.hidden = false;
    const ctx = els.overlay.getContext('2d');
    ctx.clearRect(0, 0, els.overlay.width, els.overlay.height);
    els.statusBadge.dataset.level = 'idle';
    els.statusTitle.textContent = 'READY';
    els.statusMessage.textContent = 'Choose a source to begin.';
    els.statusMessage.dataset.level = 'idle';
    els.sourceLabel.textContent = 'No source';
    els.sourceLabel.title = '';
    updateCameraPermissionUi();
  } finally {
    state.homeBusy = false;
  }
}

// ---------------------------------------------------------------------------
// Event wiring + init
// ---------------------------------------------------------------------------

function wireEvents() {
  for (const btn of els.exerciseSelect.querySelectorAll('button')) {
    btn.addEventListener('click', () => {
      state.exercise = btn.dataset.ex;
      state.analyzer.setExercise(state.exercise);
      updateExerciseUi();
    });
  }

  els.startCameraBtn.addEventListener('click', () => {
    startCamera();
  });

  els.chooseVideoBtn.addEventListener('click', () => {
    els.fileInput.value = '';
    els.fileInput.click();
  });

  els.fileInput.addEventListener('change', (event) => {
    const file = event.target.files?.[0];
    if (file) loadVideoFile(file);
  });

  els.primaryBtn.addEventListener('click', () => {
    startNewSet();
  });

  els.flipBtn.addEventListener('click', () => {
    restartCameraWithFacing();
  });

  els.playPauseBtn.addEventListener('click', () => {
    togglePlayPause();
  });

  els.restartVideoBtn.addEventListener('click', () => {
    restartVideo();
  });

  els.newVideoBtn.addEventListener('click', () => {
    chooseAnotherVideo();
  });

  els.soundBtn.addEventListener('click', () => {
    state.soundOn = !state.soundOn;
    ensureAudio();
    updateSoundButton();
  });

  els.homeBtn.addEventListener('click', () => {
    exitToHome();
  });

  els.permHelpBtn.addEventListener('click', () => {
    const kind = state.inAppBrowser
      ? 'inapp'
      : !window.isSecureContext
        ? 'insecure'
        : state.lastCameraPermission === 'denied'
          ? 'denied'
          : 'explain';
    openPermissionModal(kind);
  });

  els.permRetryBtn.addEventListener('click', () => {
    hidePermissionModal();
    startCamera();
  });

  els.permCloseBtn.addEventListener('click', () => {
    hidePermissionModal();
  });

  els.permModal.addEventListener('click', (event) => {
    if (event.target === els.permModal) hidePermissionModal();
  });

  els.video.addEventListener('ended', () => {
    if (state.mode === 'file') {
      updatePlayPauseLabel();
      state.lastRenderedKey = '';
      refreshSnapshot(true);
    }
  });

  els.video.addEventListener('play', () => {
    updatePlayPauseLabel();
  });
  els.video.addEventListener('pause', () => {
    updatePlayPauseLabel();
  });

  const onStageResize = () => {
    resizeCanvas();
    if (state.mode === 'file') chooseFileFit();
    drawOverlay();
  };
  window.addEventListener('resize', onStageResize);

  if ('ResizeObserver' in window) {
    const observer = new ResizeObserver(onStageResize);
    observer.observe(els.stage);
  }
}

function init() {
  for (const el of document.querySelectorAll('[data-version]')) {
    el.textContent = APP_VERSION;
  }
  els.definitionText.textContent = FATIGUE_TEXT.definition;
  els.disclaimerText.textContent = FATIGUE_TEXT.disclaimer;
  updateSoundButton();
  updateExerciseUi();
  updateControlsVisibility();
  wireEvents();
  initCameraPermissionState();
  resetSetUi();
  if (!window.matchMedia('(display-mode: standalone)').matches) {
    els.installHint.hidden = false;
  }
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('./sw.js').catch((err) => {
        console.warn('Service worker registration failed', err);
      });
    });
  }
  requestAnimationFrame(frameLoop);
}

init();
