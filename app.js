import { FilesetResolver, ImageSegmenter, PoseLandmarker } from "./vendor/tasks-vision/vision_bundle.mjs";
import { measure, GreenHold, soloPose, pixelResult, COLORS } from "./measure.js?v=range2";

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
const hold = new GreenHold();
let loadingTimer, lastVideoTime;

let segmenter = null;
let stream = null;
let currentDeviceId = null;
let running = false; // camera is open and the loop may segment
let frozen = false;
let poseModel, pose, final;
const shot = document.createElement("canvas");
shot.style.transform = "scaleX(-1)";
shot.hidden = true;
stage.insertBefore(shot, canvas);
const cameraContext = shot.getContext("2d");
const zoom = document.createElement("canvas");
let crop = null, searchIndex = 0;

function detectionInput() {
  const {width:w,height:h} = shot;
  crop = null;
  pose = soloPose(poseModel.detect(shot).landmarks);
  const torso = pose && (pose[23].y + pose[24].y - pose[11].y - pose[12].y)*h/2;
  if (pose && torso >= Math.min(w,h)*.13) return shot;

  // Retry on a native-resolution square. Sweep across the frame on misses.
  const position = [.5,.25,.75][searchIndex++ % 3];
  const cx = pose ? (1-(pose[11].x+pose[12].x)/2)*w : w*(w>h ? position : .5);
  const cy = pose ? (pose[23].y+pose[24].y)*h/2 : h*(h>w ? position : .5);
  const side = Math.min(w,h,Math.ceil(Math.max(torso*6, Math.min(w,h)*.68)));
  const x = Math.max(0,Math.min(w-side,Math.round(cx-side/2)));
  const y = Math.max(0,Math.min(h-side,Math.round(cy-side/2)));
  if (zoom.width !== side || zoom.height !== side) zoom.width = zoom.height = side;
  zoom.getContext("2d").drawImage(shot,x,y,side,side,0,0,side,side);
  const retry = soloPose(poseModel.detect(zoom).landmarks);
  if (!retry) return shot;
  crop = {x,y,side};
  pose = retry.map(k => ({...k,x:1-(x+(1-k.x)*side)/w,y:(y+k.y*side)/h}));
  return zoom;
}
let lastSegAt = -Infinity;

function setStatus(text) {
  statusEl.textContent = text;
  $("closer").hidden = !/move closer/i.test(text);
}

// ---------- model ----------

async function loadSegmenter() {
  setStatus("Loading model…");
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  poseModel = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: {modelAssetPath: "./models/pose_landmarker_lite.task"},
    runningMode: "IMAGE", numPoses: 1, minPoseDetectionConfidence: .40,
    minPosePresenceConfidence: .40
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
  clearTimeout(loadingTimer);
  $("loading").hidden = true;
  $("closer").hidden = true;
  hold.reset();
  final = null;
  shot.hidden = true;
  frozen = false;
  againBtn.hidden = true;
  $("ape").textContent = "—";
  $("detail").textContent = "";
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
  if (!cm) throw new Error("Missing camera mask");
  const {width:w,height:h} = shot;
  let raw = new Uint8Array(cm.getAsUint8Array());
  cm.close();
  if (crop) {
    const {x,y,side} = crop;
    const full = new Uint8Array(w*h);
    for (let row=0;row<side;row++)
      full.set(raw.subarray(row*side,(row+1)*side),(row+y)*w+x);
    raw = full;
  }

  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const m = measure(mirrorRows(raw,w,h),w,h,pose);
  if (crop && m.ready) {
    const {x,y,side} = crop;
    const points = Object.values(m.people[0].extremes);
    if (points.some(([px,py]) => px <= w-x-side+2 || px >= w-x-3 ||
        py <= y+2 || py >= y+side-3)) {
      m.ready = false;
      m.message = "Center your whole body in view";
    }
  }
  const progress = hold.update(m.ready, performance.now());
  const colors = [m.ready ? GREEN : RED];
  drawPeople(m, colors, colors);
  setStatus(m.ready ? `Hold still · ${Math.floor(progress*100)}%` : m.message);
  if (progress < 1) return;

  frozen = true;
  shot.hidden = false;
  video.pause();
  $("loading").hidden = false;
  setStatus("Frame captured");
  loadingTimer = setTimeout(() => {
    final = pixelResult(m);
    drawPeople(m, colors, colors);
    $("ape").textContent = final.ape.toFixed(2);
    $("detail").textContent = `Fingertip to fingertip ${final.span} px · Head to feet ${final.height} px`;
    $("loading").hidden = true;
    againBtn.hidden = false;
    setStatus("Measurement complete");
  }, 800);
}

function frame(now) {
  requestAnimationFrame(frame);
  if (!running || frozen || !segmenter || video.readyState < 2) return;
  if (now - lastSegAt < SEG_INTERVAL_MS) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  lastSegAt = now;
  try {
    if (shot.width !== video.videoWidth || shot.height !== video.videoHeight) {
      shot.width = video.videoWidth;
      shot.height = video.videoHeight;
    }
    cameraContext.drawImage(video, 0, 0);
    segmenter.segmentForVideo(detectionInput(), performance.now(), onResult);
  } catch (err) {
    console.error(err);
    hold.reset();
    ctx.clearRect(0,0,canvas.width,canvas.height);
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
    const label = final ? final.ape.toFixed(2) : res.ready ? "Hold 1 s" : "Adjust";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#fff";
    ctx.strokeText(label, tx, ty);
    ctx.fillStyle = c;
    ctx.fillText(label, tx, ty);
  });
}
