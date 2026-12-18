import { FilesetResolver, ImageSegmenter } from "./vendor/tasks-vision/vision_bundle.mjs";
import { measure, Tracker, COLORS } from "./measure.js";

const MODEL_PATH = "./models/selfie_multiclass_256x256.tflite";
const WASM_PATH = "./vendor/tasks-vision/wasm";
const SEG_INTERVAL_MS = 100; // ~10 fps

const MAUVE = COLORS.mauve;
const GREEN = COLORS.green;
const RED = COLORS.red;

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const stage = $("stage");
const statusEl = $("status");
const progressEl = $("progress");
const fillEl = $("fill");
const startBtn = $("start");
const cameraSel = $("camera");
const againBtn = $("again");
const cols = {
  left: { col: $("col-left"), ape: $("ape-left"), detail: $("detail-left") },
  right: { col: $("col-right"), ape: $("ape-right"), detail: $("detail-right") },
};

let segmenter = null;
let stream = null;
let currentDeviceId = null;
let running = false; // camera is open and the loop may segment
let frozen = false; // tracker finished; result is shown and frozen
let lastGood = null; // last measure() result that had exactly 2 people
const tracker = new Tracker();
let lastSegAt = -Infinity;

function setStatus(text) {
  statusEl.textContent = text;
}

// ---------- model ----------

async function loadSegmenter() {
  setStatus("Loading model…");
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_PATH, delegate },
    runningMode: "VIDEO",
    outputCategoryMask: true,
    outputConfidenceMasks: false,
  });
  try {
    segmenter = await ImageSegmenter.createFromOptions(fileset, options("GPU"));
  } catch (err) {
    console.warn("GPU delegate failed, falling back to CPU", err);
    segmenter = await ImageSegmenter.createFromOptions(fileset, options("CPU"));
  }
  setStatus(running ? "" : "Press Start camera.");
}

loadSegmenter().catch((err) => {
  console.error(err);
  setStatus("Could not load the model: " + err.message);
});

// ---------- camera ----------

async function getStream(deviceId) {
  const videoC = { width: { ideal: 1280 }, height: { ideal: 720 } };
  if (deviceId) videoC.deviceId = { exact: deviceId };
  try {
    return await navigator.mediaDevices.getUserMedia({ video: videoC, audio: false });
  } catch (err) {
    return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  }
}

async function populateCameras() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter(
    (d) => d.kind === "videoinput"
  );
  cameraSel.replaceChildren(
    ...devices.map((d, i) => new Option(d.label || `Camera ${i + 1}`, d.deviceId))
  );
  cameraSel.value = currentDeviceId ?? "";
  cameraSel.hidden = devices.length <= 1;
}

function resetMeasurement() {
  tracker.reset();
  frozen = false;
  lastGood = null;
  againBtn.hidden = true;
  progressEl.hidden = true;
  fillEl.style.width = "0";
  for (const side of Object.keys(cols)) {
    cols[side].col.style.color = "";
    cols[side].ape.textContent = "\u2014";
    cols[side].detail.textContent = "";
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

async function openCamera(deviceId) {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  running = false;
  stream = await getStream(deviceId);
  video.srcObject = stream;
  await video.play();
  currentDeviceId = stream.getVideoTracks()[0]?.getSettings().deviceId ?? null;
  await populateCameras();
  resetMeasurement();
  running = true;
  if (segmenter) setStatus("");
}

video.addEventListener("loadedmetadata", () => {
  stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
});

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    await openCamera(null);
    startBtn.hidden = true;
  } catch (err) {
    console.error(err);
    setStatus("Camera error: " + err.message);
  } finally {
    startBtn.disabled = false;
  }
});

cameraSel.addEventListener("change", () => {
  openCamera(cameraSel.value).catch((err) => {
    console.error(err);
    setStatus("Camera error: " + err.message);
  });
});

againBtn.addEventListener("click", () => {
  resetMeasurement();
  video.play().catch(() => {});
  setStatus("");
});

// ---------- segmentation loop ----------

// The categoryMask is in camera (unmirrored) space; the video is shown mirrored.
// Flip each row so measure()'s "left" is the screen's left.
function mirrorRows(src, w, h) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) out[row + x] = src[row + (w - 1 - x)];
  }
  return out;
}

function onResult(result) {
  const cm = result.categoryMask;
  if (!cm) return;
  const w = cm.width;
  const h = cm.height;
  const raw = new Uint8Array(cm.getAsUint8Array()); // copy before closing
  cm.close();

  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const m = measure(mirrorRows(raw, w, h), w, h);
  if (m.people.length === 2) lastGood = m;

  const st = tracker.update(m, performance.now());
  if (st.phase === "done") {
    finish(st);
  } else {
    render(st, m);
  }
}

function frame(now) {
  requestAnimationFrame(frame);
  if (!running || frozen || !segmenter || video.readyState < 2) return;
  if (now - lastSegAt < SEG_INTERVAL_MS) return;
  lastSegAt = now;
  try {
    segmenter.segmentForVideo(video, performance.now(), onResult);
  } catch (err) {
    console.error(err);
    setStatus("Segmentation error: " + err.message);
  }
}
requestAnimationFrame(frame);

// ---------- drawing and UI ----------

function drawPeople(res, colors) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!res) return;

  res.people.forEach((p, i) => {
    const c = colors[i] ?? MAUVE;
    const xs = p.box.map((q) => q[0]);
    const ys = p.box.map((q) => q[1]);

    ctx.strokeStyle = c;
    ctx.lineWidth = 2;
    ctx.beginPath();
    p.box.forEach(([x, y], k) => (k === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.closePath();
    ctx.stroke();

    ctx.fillStyle = c;
    for (const key of ["left", "right", "top", "bottom"]) {
      const [x, y] = p.extremes[key];
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.font = "600 22px system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif";
    ctx.textBaseline = "bottom";
    let ty = Math.min(...ys) - 8;
    if (ty < 24) ty = Math.max(...ys) + 26; // no room above: put the label below
    const tx = Math.min(...xs);
    const label = p.ape.toFixed(2);
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#fff";
    ctx.strokeText(label, tx, ty);
    ctx.fillStyle = c;
    ctx.fillText(label, tx, ty);
  });
}

function render(st, m) {
  setStatus(st.message);
  if (st.phase === "measuring") {
    progressEl.hidden = false;
    fillEl.style.width = `${Math.round(st.progress * 100)}%`;
  } else {
    progressEl.hidden = true;
  }
  drawPeople(m, [MAUVE, MAUVE]);
}

function finish(st) {
  frozen = true;
  progressEl.hidden = true;
  setStatus(st.message);

  const f = st.final;
  // Index 0 = left person, index 1 = right person (measure() sorts left to right).
  const colors =
    f.winner === "tie" ? [MAUVE, MAUVE] : f.winner === "left" ? [GREEN, RED] : [RED, GREEN];

  drawPeople(lastGood, colors);

  ["left", "right"].forEach((side, i) => {
    const d = f[side];
    cols[side].col.style.color = colors[i];
    cols[side].ape.textContent = d.ape.toFixed(2);
    cols[side].detail.textContent =
      `span ${Math.round(d.span)} px \u00b7 height ${Math.round(d.height)} px`;
  });

  againBtn.hidden = false;
  video.pause();
}
