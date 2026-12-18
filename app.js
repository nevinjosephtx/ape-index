import { FilesetResolver, ImageSegmenter, PoseLandmarker } from "./vendor/tasks-vision/vision_bundle.mjs";
import { measure, Session, capture, COLORS } from "./measure.js";

const MODEL_PATH = "./models/selfie_multiclass_256x256.tflite";
const WASM_PATH = "./vendor/tasks-vision/wasm";
const SEG_INTERVAL_MS = 100; // ~10 fps

const MAUVE = COLORS.mauve;
const GREEN = COLORS.green;
const RED = COLORS.red;
const TINT_ALPHA = 0.4;

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const stage = $("stage");
const statusEl = $("status");


const startBtn = $("start");
const cameraSel = $("camera");
const againBtn = $("again");
const cols = {
  left: { col: $("col-left"), label: $("col-left").querySelector(".label"), ape: $("ape-left"), detail: $("detail-left") },
  right: { col: $("col-right"), label: $("col-right").querySelector(".label"), ape: $("ape-right"), detail: $("detail-right") },
};

let segmenter = null;
let stream = null;
let currentDeviceId = null;
let running = false; // camera is open and the loop may segment
let frozen = false;
let lastGood = null;
const session = new Session();
let poseModel, poses, final;
const shot = document.createElement("canvas");
shot.style.transform = "scaleX(-1)";
shot.hidden = true;
stage.insertBefore(shot, canvas);
const cameraContext = shot.getContext("2d");
let lastSegAt = -Infinity;

function setStatus(text) {
  statusEl.textContent = text;
}

// ---------- model ----------

async function loadSegmenter() {
  setStatus("Loading model…");
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  poseModel = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: {modelAssetPath: "./models/pose_landmarker_lite.task"},
    runningMode: "IMAGE", numPoses: 2, minPoseDetectionConfidence: .65
  });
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
  session.reset();
  shot.hidden = true;
  frozen = false;
  lastGood = null;
  againBtn.hidden = true;


  for (const side of Object.keys(cols)) {
    cols[side].col.style.color = "";
    cols[side].ape.style.color = "";
    cols[side].ape.textContent = "\u2014";
    cols[side].detail.textContent = "";
  }
  cols.left.label.textContent = "Left";
  cols.right.col.hidden = false;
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

  const m = measure(mirrorRows(raw, w, h), w, h, poses, session.count);
  if (m.ready) lastGood = m;

  const st = capture(m);
  if (st.final) {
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
    if (shot.width !== video.videoWidth || shot.height !== video.videoHeight) {
      shot.width = video.videoWidth;
      shot.height = video.videoHeight;
    }
    cameraContext.drawImage(video, 0, 0);
    poses = session.select(poseModel.detect(shot).landmarks);
    segmenter.segmentForVideo(shot, performance.now(), onResult);
  } catch (err) {
    console.error(err);
    setStatus("Segmentation error: " + err.message);
  }
}
requestAnimationFrame(frame);

// ---------- drawing and UI ----------

// Paints each person's silhouette (from measure()'s labels) with a translucent color.
// colors[i] is the color for person i; one ImageData buffer is reused across frames.
let tintImage = null;
function tintSilhouettes(labels, colors) {
  if (!tintImage || tintImage.width !== canvas.width || tintImage.height !== canvas.height) {
    tintImage = ctx.createImageData(canvas.width, canvas.height);
  }
  const data = tintImage.data;
  data.fill(0);
  const rgb = colors.map((hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16)));
  const alpha = Math.round(TINT_ALPHA * 255);
  for (let i = 0; i < labels.length; i++) {
    const label = labels[i];
    if (!label || !rgb[label - 1]) continue;
    const [r, g, b] = rgb[label - 1];
    const o = i * 4;
    data[o] = r;
    data[o + 1] = g;
    data[o + 2] = b;
    data[o + 3] = alpha;
  }
  ctx.putImageData(tintImage, 0, 0);
}

// silhouetteColors[i] tints person i; boxColors[i] colors person i's box and dots.
function drawPeople(res, boxColors, silhouetteColors) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!res) return;
  tintSilhouettes(res.labels, silhouetteColors);

  res.people.forEach((p, i) => {
    const c = boxColors[i] ?? MAUVE;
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
    const label = frozen ? final[i ? "right" : "left"].ape.toFixed(2)
      : p.issues.length || res.issues.length ? "Adjust" : "Ready";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#fff";
    ctx.strokeText(label, tx, ty);
    ctx.fillStyle = c;
    ctx.fillText(label, tx, ty);
  });
}

function render(st, m) {
  againBtn.hidden = !session.count;
  againBtn.textContent = "Reset participants";
  setStatus(st.message);
  cols.right.col.hidden = session.count === 1;
  cols.left.label.textContent = cols.right.col.hidden ? "You" : "Left";
  const live = m.people.map(p => p.issues.length || m.issues.length ? RED : GREEN);
  drawPeople(m, live, live);
}

function finish(st) {
  againBtn.textContent = "Measure again";
  frozen = true;
  shot.hidden = false;
  final = st.final;
  cols.right.col.hidden = st.final.winner === "solo";
  cols.left.label.textContent = cols.right.col.hidden ? "You" : "Left";

  setStatus(st.message);

  const f = st.final;
  const solo = f.winner === "solo";
  // Index 0 = left person, index 1 = right person (measure() sorts left to right).
  const colors = lastGood.people.map(() => GREEN);
  drawPeople(lastGood, colors, colors);

  const shown = solo ? ["left"] : ["left", "right"];
  shown.forEach((side, i) => {
    const d = f[side];
    cols[side].col.style.color = colors[i];
    cols[side].ape.textContent = d.ape.toFixed(2);
    cols[side].detail.textContent =
      `span ${Math.round(d.span)} px \u00b7 height ${Math.round(d.height)} px`;
  });

  if (solo) {
    cols.left.label.textContent = "You";
    cols.left.col.style.color = "";
    cols.left.ape.style.color = "#111";
    cols.right.col.hidden = true;
  }

  againBtn.hidden = false;
  video.pause();
}
