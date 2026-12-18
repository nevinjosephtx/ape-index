import { test } from "node:test";
import assert from "node:assert/strict";
import { measure, Tracker } from "../measure.js";

const W = 640;
const H = 480;

// Paint rectangles [x0, y0, x1, y1] (inclusive, image coords) into a mask.
// If deg is set, the rectangles are rotated by deg about (cx, cy).
function paint(mask, rects, { cx = 0, cy = 0, deg = 0 } = {}) {
  const rad = (deg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      // Map the pixel back into the unrotated local frame.
      const dx = x - cx;
      const dy = y - cy;
      const u = dx * c + dy * s + cx;
      const v = -dx * s + dy * c + cy;
      if (rects.some(([x0, y0, x1, y1]) => u >= x0 && u <= x1 && v >= y0 && v <= y1)) {
        mask[y * W + x] = 1;
      }
    }
  }
}

// A T-pose person: body rectangle plus a horizontal arm rectangle.
// Span is the arm span in px, height is head-to-foot in px.
function tPose({ cx, top, height, span, deg = 0 }) {
  const cy = top + height / 2;
  return {
    rects: [
      [cx - 30, top, cx + 30, top + height - 1],
      [cx - span / 2, top + 0.2 * height, cx + span / 2, top + 0.2 * height + 40],
    ],
    cx,
    cy,
    deg,
  };
}

function scene(people) {
  const mask = new Uint8Array(W * H);
  for (const p of people) paint(mask, p.rects, { cx: p.cx, cy: p.cy, deg: p.deg });
  return mask;
}

// Two level people side by side with a gap between their arms.
// Left ape 286/259 ≈ 1.10, right ape 247/259 ≈ 0.95.
function twoPeople(leftSpan = 286, rightSpan = 247) {
  return [
    tPose({ cx: 160, top: 100, height: 260, span: leftSpan }),
    tPose({ cx: 480, top: 100, height: 260, span: rightSpan }),
  ];
}

// Feed a fixed result at 10 fps for a given duration; returns the last state.
function feed(tracker, result, fromMs, toMs) {
  let state;
  for (let t = fromMs; t <= toMs; t += 100) state = tracker.update(result, t);
  return state;
}

test("two level T-poses: ape, sorting and ready", () => {
  const r = measure(scene(twoPeople()), W, H);
  assert.equal(r.people.length, 2);
  assert.equal(r.ready, true);
  assert.deepEqual(r.issues, []);
  // Left person is the one on the left of the image.
  assert.ok(r.people[0].extremes.left[0] < r.people[1].extremes.left[0]);
  assert.ok(Math.abs(r.people[0].ape - 1.1) < 0.02, `left ape ${r.people[0].ape}`);
  assert.ok(Math.abs(r.people[1].ape - 0.95) < 0.02, `right ape ${r.people[1].ape}`);
  assert.ok(Math.abs(r.people[0].span - 286) <= 1);
  assert.ok(Math.abs(r.people[0].height - 259) <= 1);
  assert.ok(Math.abs(r.tiltDeg) < 0.5);
  assert.equal(r.people[0].box.length, 4);
});

test("tilted person: tilt recovered and ape unchanged", () => {
  const level = measure(scene(twoPeople()), W, H);
  const tilted = [
    tPose({ cx: 160, top: 100, height: 260, span: 286, deg: 8 }),
    tPose({ cx: 480, top: 100, height: 260, span: 247 }),
  ];
  const r = measure(scene(tilted), W, H);
  assert.equal(r.people.length, 2);
  assert.ok(Math.abs(r.people[0].tiltDeg - 8) < 1.5, `tilt ${r.people[0].tiltDeg}`);
  assert.equal(r.ready, false);
  assert.ok(Math.abs(r.people[0].ape - level.people[0].ape) < 0.03, `ape ${r.people[0].ape}`);
});

test("feet touching bottom edge: Feet are out of frame, not ready", () => {
  const people = [
    tPose({ cx: 160, top: 100, height: 260, span: 286 }),
    tPose({ cx: 480, top: 220, height: 260, span: 247 }), // bottom at y=479
  ];
  const r = measure(scene(people), W, H);
  assert.equal(r.ready, false);
  assert.ok(r.people[1].issues.includes("Feet are out of frame"), JSON.stringify(r.people[1].issues));
});

test("hand touching left edge: Left hand is out of frame, not ready", () => {
  const people = [
    tPose({ cx: 100, top: 100, height: 260, span: 286 }), // left arm clipped at x=0
    tPose({ cx: 480, top: 100, height: 260, span: 247 }),
  ];
  const r = measure(scene(people), W, H);
  assert.equal(r.ready, false);
  assert.ok(r.people[0].issues.includes("Left hand is out of frame"), JSON.stringify(r.people[0].issues));
});

test("one person level T-pose: ready, labels mark only that person", () => {
  const mask = scene([tPose({ cx: 320, top: 100, height: 260, span: 286 })]);
  const r = measure(mask, W, H);
  assert.equal(r.people.length, 1);
  assert.deepEqual(r.issues, []);
  assert.equal(r.ready, true);
  const area = mask.reduce((n, v) => n + (v ? 1 : 0), 0);
  let count = 0;
  for (const v of r.labels) {
    assert.ok(v === 0 || v === 1, `unexpected label ${v}`);
    if (v === 1) count++;
  }
  assert.equal(count, area);
});

test("arms touching: person issue Step apart, not ready", () => {
  const r = measure(scene([tPose({ cx: 320, top: 100, height: 260, span: 620 })]), W, H);
  assert.deepEqual(r.issues, []);
  assert.equal(r.people[0].issues[0], "Step apart, you are touching");
  assert.equal(r.ready, false);
  assert.equal(new Tracker().update(r, 0).message, "Person: Step apart, you are touching");
});

test("two people: labels are 1 on the left person and 2 on the right", () => {
  const mask = scene(twoPeople());
  const r = measure(mask, W, H);
  for (let i = 0; i < mask.length; i++) {
    const x = i % W;
    if (!mask[i]) assert.equal(r.labels[i], 0, `pixel ${i} should be 0`);
    else assert.equal(r.labels[i], x < 320 ? 1 : 2, `pixel ${i} label`);
  }
});

test("empty mask: No one in frame", () => {
  const r = measure(new Uint8Array(W * H), W, H);
  assert.equal(r.people.length, 0);
  assert.deepEqual(r.issues, ["No one in frame"]);
  assert.equal(r.tiltDeg, 0);
  assert.equal(r.ready, false);
});

test("tiny noise blobs are ignored", () => {
  const mask = scene(twoPeople());
  // Specks of 9 px and 16 px scattered around the frame.
  for (const [x0, y0, size] of [[10, 300, 3], [600, 20, 3], [320, 450, 4], [60, 60, 4]]) {
    for (let y = y0; y < y0 + size; y++) for (let x = x0; x < x0 + size; x++) mask[y * W + x] = 1;
  }
  const r = measure(mask, W, H);
  assert.equal(r.people.length, 2);
  assert.equal(r.ready, true);
  assert.deepEqual(r.issues, []);
});

test("a third large blob: Only two people in frame", () => {
  const mask = scene(twoPeople());
  paint(mask, [[230, 300, 359, 429]]); // 130x130 square: more than half of a person, less than one
  const r = measure(mask, W, H);
  assert.ok(r.issues.includes("Only two people in frame"), JSON.stringify(r.issues));
  assert.equal(r.ready, false);
});

test("performance: 640x480 with two people under 40 ms", () => {
  const mask = scene(twoPeople());
  measure(mask, W, H); // warm up
  const runs = 5;
  const start = performance.now();
  for (let i = 0; i < runs; i++) measure(mask, W, H);
  const perRun = (performance.now() - start) / runs;
  assert.ok(perRun < 40, `measure took ${perRun.toFixed(1)} ms`);
});

test("Tracker: 6 s of ready results at 10 fps finishes with the correct winner", () => {
  const result = measure(scene(twoPeople()), W, H);
  const tracker = new Tracker();
  const early = feed(tracker, result, 0, 4900);
  assert.equal(early.phase, "measuring");
  assert.ok(early.progress > 0.9 && early.progress < 1);

  const done = feed(tracker, result, 5000, 6000);
  assert.equal(done.phase, "done");
  assert.equal(done.progress, 1);
  assert.equal(done.message, "Done");
  assert.equal(done.final.winner, "left");
  assert.ok(Math.abs(done.final.left.ape - 1.1) < 0.02);
  assert.ok(Math.abs(done.final.right.ape - 0.95) < 0.02);

  // Done stays done, even if people leave.
  const after = tracker.update(measure(new Uint8Array(W * H), W, H), 7000);
  assert.equal(after.phase, "done");
  assert.equal(after.final.winner, "left");
});

test("Tracker: solo run of 6 s at 10 fps finishes with winner solo", () => {
  const result = measure(scene([tPose({ cx: 320, top: 100, height: 260, span: 286 })]), W, H);
  const tracker = new Tracker();
  const done = feed(tracker, result, 0, 6000);
  assert.equal(done.phase, "done");
  assert.equal(done.final.winner, "solo");
  assert.equal(done.final.right, null);
  assert.ok(Math.abs(done.final.left.ape - 1.1) < 0.02);
});

test("Tracker: person count change while measuring resets after 600 ms", () => {
  const two = measure(scene(twoPeople()), W, H);
  const solo = measure(scene([tPose({ cx: 320, top: 100, height: 260, span: 286 })]), W, H);
  const tracker = new Tracker();
  feed(tracker, two, 0, 3000);
  const during = feed(tracker, solo, 3100, 3500);
  assert.equal(during.phase, "measuring"); // under 600 ms: not reset yet
  const restarted = feed(tracker, solo, 3600, 4000);
  assert.equal(restarted.phase, "measuring");
  assert.ok(restarted.progress < 0.1, `progress ${restarted.progress} should restart from zero`);
  const done = feed(tracker, solo, 4100, 8900);
  assert.equal(done.phase, "done");
  assert.equal(done.final.winner, "solo");
});

test("Tracker: a 1 s gap of not-ready resets to waiting", () => {
  const ready = measure(scene(twoPeople()), W, H);
  const notReady = measure(new Uint8Array(W * H), W, H);
  const tracker = new Tracker();
  feed(tracker, ready, 0, 3000);
  const during = feed(tracker, notReady, 3100, 3500);
  assert.equal(during.phase, "measuring"); // under 600 ms so far: not reset yet
  const reset = feed(tracker, notReady, 3600, 4000);
  assert.equal(reset.phase, "waiting");
  assert.equal(reset.progress, 0);
  assert.equal(reset.message, "No one in frame");
});

test("Tracker: a short glitch under 600 ms does not reset", () => {
  const ready = measure(scene(twoPeople()), W, H);
  const notReady = measure(new Uint8Array(W * H), W, H);
  const tracker = new Tracker();
  feed(tracker, ready, 0, 2000);
  feed(tracker, notReady, 2100, 2400);
  const s = feed(tracker, ready, 2500, 5500);
  assert.equal(s.phase, "done");
  assert.equal(s.final.winner, "left");
});

test("Tracker: identical apes give a tie", () => {
  const result = measure(scene([
    tPose({ cx: 160, top: 100, height: 260, span: 286 }),
    tPose({ cx: 480, top: 100, height: 260, span: 286 }),
  ]), W, H);
  const tracker = new Tracker();
  const s = feed(tracker, result, 0, 6000);
  assert.equal(s.phase, "done");
  assert.equal(s.final.winner, "tie");
});

test("Reject unequal reach, bent arms and unequal arm thickness", () => {
  for (const arms of [
    [[210, 152, 460, 192]],
    [[180, 152, 400, 192], [400, 171, 460, 211]],
    [[180, 152, 320, 192], [320, 162, 460, 182]],
  ]) {
    const mask = new Uint8Array(W * H);
    paint(mask, [[290, 100, 350, 359], ...arms]);
    assert.equal(measure(mask, W, H).ready, false);
  }
});

test("A bad frame at the deadline cannot finalize a ratio", () => {
  const tracker = new Tracker();
  const good = measure(scene(twoPeople()), W, H);
  feed(tracker, good, 0, 4900);
  const invalid = tracker.update(measure(scene([]), W, H), 5000);
  assert.equal(invalid.final, null);
  assert.equal(invalid.capturing, false);
  assert.equal(tracker.update(good, 5100).phase, "done");
});

test("Tracker: reset() returns to waiting", () => {
  const ready = measure(scene(twoPeople()), W, H);
  const tracker = new Tracker();
  feed(tracker, ready, 0, 6000);
  tracker.reset();
  const s = tracker.state();
  assert.equal(s.phase, "waiting");
  assert.equal(s.final, null);
  assert.equal(s.progress, 0);
});
