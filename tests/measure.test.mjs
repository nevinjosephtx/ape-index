import { test } from "node:test";
import assert from "node:assert/strict";
import { measure, soloPose, GreenHold, pixelResult } from "../measure.js";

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

const read = (mask, x=320) => measure(mask,W,H,soloPose([pose(x)]));

test("only the selected torso contributes pixels", () => {
  const r = read(scene(twoPeople()),160);
  assert.equal(r.people.length,1);
  assert.equal(r.labels[200*W+480],0);
  assert.equal(r.ready,true,r.message);
  assert.deepEqual(pixelResult(r),{span:286,height:259,ape:286/259});
});

test("green must last a continuous second", () => {
  const hold = new GreenHold();
  for (let t=0;t<1000;t+=100) assert.ok(hold.update(true,t)<1);
  assert.equal(hold.update(true,999),.999);
  assert.equal(hold.update(true,1000),1);
  assert.equal(hold.update(false,1100),0);
  assert.equal(hold.update(true,1200),0);
  assert.equal(hold.update(true,2400),0);
  hold.reset();
  assert.equal(hold.update(true,2500),0);
});

test("missing person, cropped feet, tilted pose and clipped hand all block capture", () => {
  assert.equal(measure(scene(twoPeople()),W,H,null).ready,false);
  for (const opts of [{height:380,span:380},{deg:8},{cx:100}]) {
    const mask = scene([tPose({cx:320,top:100,height:260,span:286,...opts})]);
    const r = read(mask,opts.cx ?? 320);
    assert.equal(r.ready,false);
    assert.throws(()=>pixelResult(r));
  }
});

test("Reject unequal reach, bent arms and unequal arm thickness", () => {
  for (const arms of [
    [[210, 152, 460, 192]],
    [[180, 152, 400, 192], [400, 171, 460, 211]],
    [[180, 152, 320, 192], [320, 162, 460, 182]],
  ]) {
    const mask = new Uint8Array(W * H);
    paint(mask, [[290, 100, 350, 359], ...arms]);
    assert.equal(read(mask).ready, false);
  }
});


function pose(x) {
  return Array.from({length:33}, (_,i) => ({
    x: 1-x/W, y: (i >= 27 ? 352 : i >= 23 ? 235 : 171)/H, visibility: .99
  }));
}

test("foot visibility is required even when the silhouette looks valid", () => {
  const p = pose(160);
  const mask = scene(twoPeople());
  p[31].visibility = .1;
  const r = measure(mask,W,H,soloPose([p]));
  assert.equal(r.ready,false);
  assert.match(r.message,/feet/);
});

test("small distant silhouette stays visible despite a missing shoulder pixel", () => {
  const mask = new Uint8Array(W*H);
  paint(mask,[[312,180,328,279],[270,200,370,206]]);
  mask[200*W+320] = 0;
  const points = pose(320).map((k,i)=>({...k,y:(i>=27?277:i>=23?225:200)/H}));
  const r = measure(mask,W,H,soloPose([points]));
  assert.equal(r.people.length,1);
  assert.equal(r.ready,false);
  assert.match(r.message,/move closer/);
});

test("small full-body poses can qualify below the former area threshold", () => {
  const mask = new Uint8Array(W*H);
  paint(mask,[[310,180,330,310],[255,205,385,213]]);
  const points = pose(320).map((k,i)=>({...k,y:(i>=27?307:i>=23?245:209)/H}));
  assert.equal(measure(mask,W,H,soloPose([points])).ready,true);
  points[11].visibility=.5;
  const r = measure(mask,W,H,soloPose([points]));
  assert.equal(r.people.length,1);
  assert.equal(r.ready,false);
});

test("camera loop pauses, loads and displays frozen pixel results", async () => {
  const {readFileSync} = await import("node:fs");
  const {runInNewContext} = await import("node:vm");
  const mask = scene(twoPeople());
  const ctx = new Proxy({}, {get: (_,k) => k === "createImageData"
    ? () => ({width:W,height:H,data:new Uint8ClampedArray(W*H*4)}) : () => {}});
  const element = () => ({style:{},getContext:()=>ctx,insertBefore(){},addEventListener(){}});
  const els = {};
  const document = {createElement:element,getElementById:id=>els[id]??=element()};
  let paused = false, timer, tick, now = 0;
  Object.assign(document.getElementById("video"),{videoWidth:W, videoHeight:H,
    readyState:4,pause(){paused=true;}});
  const source = readFileSync(new URL("../app.js",import.meta.url),"utf8")
    .replace(/^import .*$/gm,"").replace(/loadSegmenter\(\)\.catch[\s\S]*?\n}\);/,"");
  runInNewContext(source + `
    running = true;
    poseModel = {detect:()=>({landmarks:[poseFixture]})};
    segmenter = {segmentForVideo:(_,t,cb)=>cb({categoryMask:maskFixture})};
  `,{document,measure,soloPose,pixelResult,GreenHold,COLORS:{green:"#00ff00"},
    poseFixture:pose(480),maskFixture:{width:W,height:H,getAsUint8Array:()=>mask,close(){}},
    requestAnimationFrame:fn=>tick=fn,setTimeout:fn=>timer=fn,performance:{now:()=>now}});
  for (;now<=1000;now+=100) {
    els.video.currentTime=now/1000;
    tick(now);
    assert.equal(paused,now===1000);
  }
  assert.equal(els.loading.hidden,false);
  timer();
  assert.equal(els.loading.hidden,true);
  assert.match(els.detail.textContent,/286 px.*259 px/);
  assert.equal(els.ape.textContent,"1.10");

  // Force a full-frame miss. A centered crop should preserve native distances.
  const side = Math.ceil(H*.68);
  const local = new Uint8Array(side*side);
  for (let y=0;y<side;y++)
    local.fill(1,y*side+153,y*side+174);
  local.fill(0,0,95*side);
  local.fill(0,226*side);
  for(let y=120;y<=128;y++) local.fill(1,y*side+98,y*side+229);
  const fixture = pose(320).map((k,i)=>({...k,x:.5,y:(i>=27?222:i>=23?160:124)/side}));
  const result = runInNewContext(source + `
    shot.width=640; shot.height=480;
    poseModel={detect:input=>({landmarks:input===shot?[]:[fixture]})};
    detectionInput();
    onResult({categoryMask:maskFixture});
    $("status").textContent
  `,{document,measure,soloPose,pixelResult,GreenHold,COLORS:{green:"#00ff00",red:"#ff0000"},
    fixture,maskFixture:{getAsUint8Array:()=>local,close(){}},
    requestAnimationFrame:()=>{},performance:{now:()=>0}});
  assert.match(result,/Hold still/);
  assert.equal(els.closer.hidden,true);
  local.fill(0,195*side);
  runInNewContext(source + `
    shot.width=640; shot.height=480;
    poseModel={detect:input=>({landmarks:input===shot?[]:[fixture]})};
    detectionInput();
    onResult({categoryMask:maskFixture});
  `,{document,measure,soloPose,pixelResult,GreenHold,COLORS:{red:"#ff0000"},
    fixture,maskFixture:{getAsUint8Array:()=>local,close(){}},
    requestAnimationFrame:()=>{},performance:{now:()=>0}});
  assert.equal(els.closer.hidden,false);
});
