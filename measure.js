// Pure measurement logic for the Ape Index page. No DOM, no dependencies.
// Works on a category mask (Uint8Array, row-major, nonzero = person pixel).

export const COLORS = { blue: "#1f4fd1", green: "#1a9b4b", red: "#d43a3a", mauve: "#b784a7" };

const MAX_TILT_DEG = 20;
const TILT_SEARCH_POINTS = 20000; // cap on pixels used while searching the tilt angle
const EDGE_PX = 2;
const APE_MIN = 0.85;
const APE_MAX = 1.2;
export class GreenHold {
  reset() { this.start = null; this.last = null; }

  update(ready, now) {
    if (!ready || now - this.last > 600) this.reset();
    if (!ready) return 0;
    this.start ??= now;
    this.last = now;
    return Math.min(1, (now - this.start) / 1000);
  }
}

export function soloPose(poses) {
  const p = poses[0];
  if (!p || ![0,11,12,23,24].every(i => p[i]?.visibility > .40 &&
      p[i].x > 0 && p[i].x < 1 && p[i].y > 0 && p[i].y < 1) ||
      p[23].y + p[24].y - p[11].y - p[12].y <= .045) return null;
  return p.map(k => ({...k, x: 1 - k.x}));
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

export function measure(mask, w, h, pose) {
  const labels = new Uint8Array(w*h);
  const empty = message => ({people: [], labels, ready: false, message});
  if (!pose) return empty("Stand facing the camera");
  const midpoint = i => Math.floor((pose[i].x + pose[i+1].x)*w/2)
    + w*Math.floor((pose[i].y + pose[i+1].y)*h/2);
  const shoulder = midpoint(11), hip = midpoint(23);
  // A single missing segmentation pixel should not erase a whole person.
  const spine = [0,.25,.5,.75,1].map(t =>
    Math.round((shoulder%w)*(1-t)+(hip%w)*t) +
    w*Math.round(Math.floor(shoulder/w)*(1-t)+Math.floor(hip/w)*t));
  const seed = spine.find(i => mask[i]);
  if (seed === undefined) return empty("Move closer or improve the lighting");
  const blob = torsoBlob(mask,w,h,seed,labels);
  if (spine.filter(i => labels[i]).length < 3 || blob.area < 80)
    return empty("Keep your whole body in view");
  const person = measurePerson(blob,w,h);
  if (blob.maxY-blob.minY < 120)
    person.issues.unshift("Detected — move closer for an accurate reading");
  else if (![0,11,12,23,24].every(i => pose[i].visibility > .65))
    person.issues.unshift("Face the camera in brighter light");
  else if (!checkFeet(pose,blob,w,h)) person.issues.unshift("Show both feet with space below them");
  return {people:[person], labels, ready: !person.issues.length,
    message: person.issues[0] || "Hold still"};
}

// Flood only the silhouette containing the detected shoulders.
function torsoBlob(mask,w,h,start,seen) {
  const n = w*h;
  const stack = new Int32Array(n);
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

  return {pixels, area:pixels.length, cx:sumX/pixels.length, cy:sumY/pixels.length,
    minX,maxX,minY,maxY};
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

// Recompute the distances between the selected endpoints on the frozen frame.
export function pixelResult(frame) {
  if (!frame.ready) throw new Error("Invalid pose");
  const {left,right,top,bottom} = frame.people[0].extremes;
  const {c,s} = rotation(frame.people[0].tiltDeg);
  const span = Math.round((right[0]-left[0])*c + (right[1]-left[1])*s);
  const height = Math.round((bottom[1]-top[1])*c - (bottom[0]-top[0])*s);
  return {span,height,ape:span/height};
}
