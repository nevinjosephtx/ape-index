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

// Pose coordinates are mirrored to match the displayed silhouette.
export class Session {
  reset() { this.count = 0; this.x = null; }

  select(poses) {
    const people = poses.filter(p => [0,11,12,23,24].every(i =>
      p[i]?.visibility > .65 && p[i].x > 0 && p[i].x < 1) &&
      (p[23].y + p[24].y - p[11].y - p[12].y) > .12)
      .map(p => p.map(k => ({...k, x: 1 - k.x})));
    const center = p => (p[11].x + p[12].x) / 2;
    if (!this.count && people.length) this.count = people.length;
    if (this.count !== 1 || !people.length) return people;
    if (this.x != null) people.sort((a,b) => Math.abs(center(a)-this.x) - Math.abs(center(b)-this.x));
    this.x = center(people[0]);
    return [people[0]];
  }
}

function checkFeet(p, blob, w, h) {
  const height = blob.maxY - blob.minY;
  const margin = Math.max(4, h * .015);
  if (blob.maxY >= h - margin) return false;
  for (const i of [27,28,29,30,31,32]) {
    const k = p[i];
    if (!k || k.visibility < .65 || k.y*h >= h-margin ||
        k.x*w < margin || k.x*w >= w-margin ||
        Math.abs(k.y*h - blob.maxY) > height * (i < 29 ? .12 : .075)) return false;
    if (!blob.pixels.some(pixel => Math.abs(pixel%w-k.x*w) < height*.035 &&
        Math.abs(Math.floor(pixel/w)-k.y*h) < height*.035)) return false;
  }
  return true;
}

export function measure(mask, w, h, poses = null, expected = 0) {
  const minArea = MIN_BLOB_FRACTION * w * h;
  const blobs = findBlobs(mask, w, h)
    .filter((b) => b.area >= minArea)
    .sort((a, b) => b.area - a.area);

  const matches = new Map();
  if (poses) {
    // Require torso landmarks inside the same component. Never assign a blob twice.
    for (const pose of poses) {
      const torso = [11, 23].map(i => Math.floor((pose[i].x+pose[i+1].x)*w/2)
        + w*Math.floor((pose[i].y+pose[i+1].y)*h/2));
      const blob = blobs.find(b => torso.every(pixel => b.pixels.includes(pixel)));
      if (blob) matches.set(blob, pose);
    }
    for (let i = blobs.length-1; i >= 0; i--) if (!matches.has(blobs[i])) blobs.splice(i,1);
  }
  const top2 = blobs.slice(0, 2).sort((a, b) => a.cx - b.cx);
  const people = top2.map((blob) => measurePerson(blob, w, h));

  // labels: 0 = background or ignored blob, 1 = people[0], 2 = people[1].
  const labels = new Uint8Array(w * h);
  top2.forEach((blob, i) => {
    for (const p of blob.pixels) labels[p] = i + 1;
  });

  const issues = [];
  if (poses) {
    if (expected && people.length !== expected) issues.push("Keep everyone fully visible and separated");
    top2.forEach((blob,i) => {
      if (!checkFeet(matches.get(blob), blob, w, h))
        people[i].issues.unshift("Show both feet with space below them");
    });
  }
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

// Capture exactly the frame that passed validation.
export function capture(result) {
  if (!result.ready) return {message: waitingMessage(result)};
  const [left,right] = result.people;
  const winner = !right ? "solo" : round2(left.ape) === round2(right.ape)
    ? "tie" : left.ape > right.ape ? "left" : "right";
  return {message: "Captured", final: {left, right: right ?? null, winner}};
}
