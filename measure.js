// Pure measurement logic for the Ape Index page. No DOM, no dependencies.
// Works on a category mask (Uint8Array, row-major, nonzero = person pixel).

export const COLORS = { blue: "#1f4fd1", green: "#1a9b4b", red: "#d43a3a", mauve: "#b784a7" };

const MIN_BLOB_FRACTION = 0.015; // blobs smaller than this share of the frame are noise
const THIRD_BLOB_FRACTION = 0.5; // a 3rd blob this big (vs the 2nd) means too many people
const MAX_TILT_DEG = 20;
const TILT_SEARCH_POINTS = 20000; // cap on pixels used while searching the tilt angle
const EDGE_PX = 2;
const APE_MIN = 0.85;
const APE_MAX = 1.2;
const TOUCHING_APE = 1.6; // a single blob this wide means the two people are touching

const GLITCH_MS = 600; // not-ready streaks longer than this reset the measurement
const MAX_JUMP = 0.08; // ape change from the running median that counts as "people moved"
const MIN_SAMPLES = 15;

export function measure(mask, w, h) {
  const minArea = MIN_BLOB_FRACTION * w * h;
  const blobs = findBlobs(mask, w, h)
    .filter((b) => b.area >= minArea)
    .sort((a, b) => b.area - a.area);

  const top2 = blobs.slice(0, 2).sort((a, b) => a.cx - b.cx);
  const people = top2.map((blob) => measurePerson(blob, w, h));

  // labels: 0 = background or ignored blob, 1 = people[0], 2 = people[1].
  const labels = new Uint8Array(w * h);
  top2.forEach((blob, i) => {
    for (const p of blob.pixels) labels[p] = i + 1;
  });

  const issues = [];
  if (blobs.length === 0) {
    issues.push("No one in frame");
  } else if (blobs.length === 1 && people[0].ape > TOUCHING_APE) {
    people[0].issues.unshift("Step apart, you are touching");
  }
  if (blobs.length >= 3 && blobs[2].area > THIRD_BLOB_FRACTION * blobs[1].area) {
    issues.push("Only two people in frame");
  }

  const tiltDeg = people.length ? people.reduce((sum, p) => sum + p.tiltDeg, 0) / people.length : 0;
  const ready =
    (people.length === 1 || people.length === 2) &&
    issues.length === 0 &&
    people.every((p) => p.issues.length === 0);

  return { people, tiltDeg, issues, ready, labels };
}

// 8-connected components via iterative flood fill.
function findBlobs(mask, w, h) {
  const n = w * h;
  const seen = new Uint8Array(n);
  const stack = new Int32Array(n);
  const blobs = [];

  for (let start = 0; start < n; start++) {
    if (!mask[start] || seen[start]) continue;

    const pixels = [];
    let sumX = 0;
    let sumY = 0;
    let minX = w, maxX = -1, minY = h, maxY = -1;
    let top = 0;
    stack[top++] = start;
    seen[start] = 1;

    while (top > 0) {
      const p = stack[--top];
      const y = (p / w) | 0;
      const x = p - y * w;
      pixels.push(p);
      sumX += x;
      sumY += y;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      for (let ny = Math.max(0, y - 1); ny <= Math.min(h - 1, y + 1); ny++) {
        for (let nx = Math.max(0, x - 1); nx <= Math.min(w - 1, x + 1); nx++) {
          const q = ny * w + nx;
          if (mask[q] && !seen[q]) {
            seen[q] = 1;
            stack[top++] = q;
          }
        }
      }
    }

    blobs.push({
      pixels,
      area: pixels.length,
      cx: sumX / pixels.length,
      cy: sumY / pixels.length,
      minX, maxX, minY, maxY,
    });
  }
  return blobs;
}

function rotation(deg) {
  const rad = (deg * Math.PI) / 180;
  return { c: Math.cos(rad), s: Math.sin(rad) };
}

// How "level" the silhouette looks when rotated by -deg about (cx, cy): the sum of squared
// pixel counts per row. Horizontal arms pile pixels into a few rows only when level, so this
// peaks at the true roll. (The tightest bounding box does NOT work: for a cross whose arms are
// about as long as the body, the box is smallest near ±20°.)
function rowSharpness(xs, ys, cx, cy, deg, rows, offset) {
  const { c, s } = rotation(deg);
  rows.fill(0);
  for (let i = 0; i < xs.length; i++) {
    const dx = xs[i] - cx;
    const dy = ys[i] - cy;
    rows[Math.round(dy * c - dx * s) + offset]++;
  }
  let score = 0;
  for (let r = 0; r < rows.length; r++) score += rows[r] * rows[r];
  return score;
}

// Camera roll for one person: the angle in [-20, 20] that makes the silhouette most level.
function findTilt(blob, w, h) {
  const { pixels, cx, cy } = blob;
  const stride = Math.ceil(pixels.length / TILT_SEARCH_POINTS);
  const xs = [];
  const ys = [];
  for (let i = 0; i < pixels.length; i += stride) {
    const y = (pixels[i] / w) | 0;
    xs.push(pixels[i] - y * w);
    ys.push(y);
  }
  const offset = Math.ceil(Math.hypot(w, h)) + 1;
  const rows = new Int32Array(2 * offset + 1);

  let best = { deg: 0, score: -1 };
  const consider = (deg) => {
    const score = rowSharpness(xs, ys, cx, cy, deg, rows, offset);
    if (score > best.score) best = { deg, score };
  };

  for (let deg = -MAX_TILT_DEG; deg <= MAX_TILT_DEG; deg++) consider(deg);
  const coarse = best.deg;
  for (let k = -4; k <= 4; k++) {
    const deg = coarse + k * 0.25;
    if (Math.abs(deg) <= MAX_TILT_DEG) consider(deg);
  }
  return best.deg;
}

// Extreme silhouette pixels in the frame rotated by -deg about (cx, cy).
// v is the rotated coordinate; x, y are the original image pixel.
function extremesAt(pixels, w, cx, cy, deg) {
  const { c, s } = rotation(deg);
  const left = { v: Infinity, x: 0, y: 0 };
  const right = { v: -Infinity, x: 0, y: 0 };
  const top = { v: Infinity, x: 0, y: 0 };
  const bottom = { v: -Infinity, x: 0, y: 0 };
  for (const p of pixels) {
    const y = (p / w) | 0;
    const x = p - y * w;
    const dx = x - cx;
    const dy = y - cy;
    const xr = dx * c + dy * s;
    const yr = dy * c - dx * s;
    if (xr < left.v) Object.assign(left, { v: xr, x, y });
    if (xr > right.v) Object.assign(right, { v: xr, x, y });
    if (yr < top.v) Object.assign(top, { v: yr, x, y });
    if (yr > bottom.v) Object.assign(bottom, { v: yr, x, y });
  }
  return { left, right, top, bottom };
}

// Check the original camera coordinates before tilt correction can hide a slope.
function poseIssue(blob, w) {
  const height = blob.maxY - blob.minY;
  if (height < 120) return "Move closer with your whole body in view";
  let sum = 0, count = 0;
  for (const pixel of blob.pixels) {
    const y = Math.floor(pixel / w) - blob.minY;
    if (y >= height * .36 && y <= height * .53) {
      sum += pixel % w;
      count++;
    }
  }
  if (!count) return "Stand upright";
  const center = sum / count;
  const left = center - blob.minX, right = blob.maxX - center;
  if (Math.min(left, right) < .91 * Math.max(left, right))
    return "Face the camera squarely and reach equally";

  // Sample each arm from just outside the shoulder to the hand.
  const arms = [left, right].map((reach, side) => {
    const bins = Array.from({ length: 7 }, () => ({ y: 0, n: 0 }));
    for (const pixel of blob.pixels) {
      const distance = (pixel % w - center) * (side ? 1 : -1);
      const bin = bins[Math.floor((distance / reach - .30) / .095)];
      if (!bin) continue;
      bin.y += Math.floor(pixel / w) - blob.minY;
      bin.n++;
    }
    return bins;
  });
  const bins = arms.flat();
  if (bins.some(b => !b.n)) return "Keep both arms fully visible";
  const levels = bins.map(b => b.y / b.n);
  if (Math.min(...levels) < .12 * height || Math.max(...levels) > .32 * height)
    return "Bring arms to shoulder height";
  if (Math.max(...levels) - Math.min(...levels) > height * .029)
    return "Straighten elbows and level both arms";
  const sizes = arms.map(arm => arm.slice(1, 6).reduce((n, b) => n + b.n, 0));
  if (Math.min(...sizes) < .74 * Math.max(...sizes))
    return "Turn both shoulders toward the camera";
  return null;
}

function measurePerson(blob, w, h) {
  const { cx, cy } = blob;
  const tiltDeg = findTilt(blob, w, h);
  const ext = extremesAt(blob.pixels, w, cx, cy, tiltDeg);

  const span = ext.right.v - ext.left.v;
  const height = Math.max(1, ext.bottom.v - ext.top.v);
  const ape = span / height;

  // Map the tilt-corrected extent rectangle back into image coordinates.
  const { c, s } = rotation(tiltDeg);
  const toImage = (xr, yr) => [cx + xr * c - yr * s, cy + xr * s + yr * c];
  const box = [
    toImage(ext.left.v, ext.top.v),
    toImage(ext.right.v, ext.top.v),
    toImage(ext.right.v, ext.bottom.v),
    toImage(ext.left.v, ext.bottom.v),
  ];

  const issues = [];
  if (blob.minY <= EDGE_PX) issues.push("Head is out of frame");
  if (blob.maxY >= h - 1 - EDGE_PX) issues.push("Feet are out of frame");
  if (blob.minX <= EDGE_PX) issues.push("Left hand is out of frame");
  if (blob.maxX >= w - 1 - EDGE_PX) issues.push("Right hand is out of frame");
  const correction = poseIssue(blob, w);
  if (correction) issues.push(correction);
  if (ape < APE_MIN || ape > APE_MAX) issues.push("Stretch arms straight out");

  const pt = (e) => [e.x, e.y];
  return {
    span,
    height,
    ape,
    tiltDeg: Math.max(-MAX_TILT_DEG, Math.min(MAX_TILT_DEG, tiltDeg)),
    box,
    extremes: { left: pt(ext.left), right: pt(ext.right), top: pt(ext.top), bottom: pt(ext.bottom) },
    issues,
  };
}

function median(values) {
  const v = values.slice().sort((a, b) => a - b);
  const mid = v.length >> 1;
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
}

const round2 = (x) => Math.round(x * 100) / 100;

function waitingMessage(result) {
  if (result.issues.length) return result.issues[0];
  const solo = result.people.length === 1;
  for (let i = 0; i < result.people.length; i++) {
    const p = result.people[i];
    if (p.issues.length) {
      const prefix = solo ? "Person: " : i === 0 ? "Left person: " : "Right person: ";
      return prefix + p.issues[0];
    }
  }
  return "Get in position";
}

// Stability tracker for the 5–10 s capture. Pure: time is passed in (ms).
export class Tracker {
  constructor({ holdMs = 5000, maxMs = 10000 } = {}) {
    this.holdMs = holdMs;
    this.maxMs = maxMs;
    this.reset();
  }

  reset() {
    this.phase = "waiting";
    this.samples = [];
    this.startMs = null;
    this.badSince = null;
    this.count = null; // people in frame when measuring started
    this.lastMs = 0;
    this.message = "Get in position";
    this.final = null;
  }

  update(result, nowMs) {
    if (this.phase === "done") return this.state();
    if (this.phase === "measuring" && nowMs - this.lastMs > GLITCH_MS) this.reset();

    // A not-ready streak that lasted too long means the people left: start over.
    if (this.phase === "measuring" && this.badSince !== null && nowMs - this.badSince > GLITCH_MS) {
      this.reset();
    }

    this.lastMs = nowMs;
    // A change in the number of people counts as "not ready" while measuring.
    const countChanged = this.phase === "measuring" && result.people.length !== this.count;
    const usable =
      result.ready && !countChanged && (this.phase === "waiting" || !this.jumped(result));
    if (usable) {
      if (this.phase === "waiting") {
        this.phase = "measuring";
        this.startMs = nowMs;
        this.samples = [];
        this.count = result.people.length;
      }
      if (this.badSince !== null) this.startMs += nowMs - this.badSince;
      this.badSince = null;
      const [a, b] = result.people;
      this.samples.push({ left: pick(a), right: b ? pick(b) : null });
      this.message = "Hold still, measuring";
    } else {
      if (this.phase === "measuring" && this.badSince === null) this.badSince = nowMs;
      this.message = result.ready ? "Hold still to restart" : waitingMessage(result);
    }

    if (usable) this.settle(nowMs);
    return this.state();
  }

  // True when either person's ape is far from the running median (they moved).
  jumped(result) {
    return result.people.some((p, i) => {
      const side = i === 0 ? "left" : "right";
      const m = median(this.samples.map((s) => s[side].ape));
      return Math.abs(p.ape - m) > MAX_JUMP;
    });
  }

  settle(nowMs) {
    if (this.phase !== "measuring") return;
    const elapsed = nowMs - this.startMs;
    const enough = this.samples.length >= MIN_SAMPLES;
    if (elapsed >= this.holdMs && enough) {
      this.finish();
    } else if (elapsed >= this.maxMs) {
      if (enough) this.finish();
      else this.reset();
    }
  }

  finish() {
    const summarize = (side) => ({
      ape: median(this.samples.map((s) => s[side].ape)),
      span: median(this.samples.map((s) => s[side].span)),
      height: median(this.samples.map((s) => s[side].height)),
    });
    const left = summarize("left");
    if (this.count === 1) {
      this.final = { left, right: null, winner: "solo" };
    } else {
      const right = summarize("right");
      const l = round2(left.ape);
      const r = round2(right.ape);
      const winner = l === r ? "tie" : l > r ? "left" : "right";
      this.final = { left, right, winner };
    }
    this.phase = "done";
    this.message = "Done";
  }

  state() {
    let progress = 0;
    if (this.phase === "done") progress = 1;
    else if (this.phase === "measuring") progress = Math.min(1, (this.lastMs - this.startMs) / this.holdMs);
    return { phase: this.phase, progress, capturing: this.phase === "measuring" && this.badSince === null, message: this.message, final: this.final };
  }
}

function pick(p) {
  return { ape: p.ape, span: p.span, height: p.height };
}
