// Choreography, footstep planner, lip-sync and camera direction for "Eternal World".
import { mulberry } from './world.js';
const PI = Math.PI, TAU = PI * 2;
export const BPM = 140.0047, T0 = 0.209, FPS = 24;
export const DURATION = 241;
const NB = (DURATION - T0) * BPM / 60;
const ss = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const angLerp = (a, b, t) => { const d = ((b - a + PI) % TAU + TAU) % TAU - PI; return a + d * t; };
export const beatOf = (t) => (t - T0) * BPM / 60;
const SX = 34;

// ---------------------------------------------------------------- root path (beat, x, z, yaw)  yaw: 0 faces +Z (south, camera side), PI faces the palace (north)
const KEYS = [
  [0, 0, -10.5, PI], [34, 0, -10.5, PI], [46, 0.3, -5, 0.15], [56, 0, -2, 0], [72, 2.8, -1, -0.3], [88, -2.8, 0.5, 0.25], [100, 0, -3, 0], [106, 0, -4.5, PI],
  [200, 0, -58, PI], [214, 0, -65.5, PI], [222, 0, -69, 0], [240, -3.5, -73, 0.4], [264, 3.5, -74, -0.3], [288, -4.5, -77, 0.4], [304, 0, -71, 0], [308, 0, -71, 1.95],
  [354, 21.5, -82, 1.57], [366, 28.5, -81, 1.2], [372, 29.5, -80, 0], [384, 31, -79, 0.3], [390, 30, -83, 2.8], [414, 34, -95.5, PI], [470, 34, -124, PI], [480, 34, -126, 0],
  [494, 32, -127, 0.3], [504, 36, -126, -0.3], [514, 34, -127, 0], [518, 34, -127, PI], [556, 34, -147.5, PI], [600, 34, -147.5, PI],
];
const WALKS = [[104, 216], [306, 368], [390, 470], [518, 558]];
const SPINS = [[246, 2, 1], [262, 2, -1], [278, 2, 1], [294, 2, -1], [486, 2, 1], [494, 2, -1], [502, 2, 1]];
const trap = (u, T) => { const a = Math.min(2, T / 2), v = 1 / (T - a), t = u * T; if (t < a) return 0.5 * v * t * t / a; if (t > T - a) return 1 - 0.5 * v * (T - t) * (T - t) / a; return 0.5 * v * a + v * (t - a); };
export function rootBase(b) {
  b = clamp(b, KEYS[0][0], KEYS[KEYS.length - 1][0]); let i = 0; while (i < KEYS.length - 2 && b > KEYS[i + 1][0]) i++;
  const [b0, x0, z0, y0] = KEYS[i], [b1, x1, z1, y1] = KEYS[i + 1]; const T = b1 - b0, u = (b - b0) / T; const s = trap(u, T);
  return { x: lerp(x0, x1, s), z: lerp(z0, z1, s), yaw: angLerp(y0, y1, ss(u)) };
}
const spinExtra = (b) => { for (const [s, d, dir] of SPINS) if (b >= s && b <= s + d) { const u = (b - s) / d; return dir * TAU * (u * u * u * (u * (6 * u - 15) + 10)); } return 0; };
const inSpin = (b, pad = 0.8) => SPINS.some(([s, d]) => b >= s - pad && b <= s + d + pad);
const walkW = (b) => { let w = 0; for (const [a, c] of WALKS) w = Math.max(w, ss((b - a) / 1.5) * (1 - ss((b - c) / 1.5))); return w; };
const isWalk = (b) => WALKS.some(([a, c]) => b >= a && b < c);
const yawFull = (b) => rootBase(b).yaw + spinExtra(b);

// ---------------------------------------------------------------- foot step planner
const modeAt = (k) => {
  if (isWalk(k)) return 'walk';
  const p = Math.floor(k / 8);
  if (k < 56) return 'still';
  if (k < 104) return ['bounce', 'touch', 'touch', 'bounce', 'march', 'touch', 'bounce', 'touch'][p % 8];
  if (k >= 216 && k < 246) return ['touch', 'bounce', 'touch', 'bounce'][p % 4];
  if (k >= 246 && k < 306) return ['march', 'touch', 'march', 'kick', 'touch', 'march', 'touch', 'kick'][p % 8];
  if (k >= 368 && k < 390) return 'touch';
  if (k >= 470 && k < 514) return ['march', 'touch', 'march', 'kick', 'touch', 'march'][p % 6];
  return 'still';
};
function lw(r, lx, lz) { const c = Math.cos(r.yaw), s = Math.sin(r.yaw); return [r.x + c * lx + s * lz, r.z - s * lx + c * lz]; }
export function buildFeet(groundY) {
  const ev = { left: [], right: [] }; const sgn = { left: 1, right: -1 };
  const mk = (side, bl, dur, lx, lz, y, o = {}) => { const r = rootBase(bl + (o.mid ?? 0.65)); const rr = { x: r.x, z: r.z, yaw: r.yaw }; const [wx, wz] = lw(rr, lx, lz); ev[side].push({ b: bl, dur, wx, wz, wy: (o.noGround ? 0 : groundY(wx, wz)) + y, yawOff: o.yaw ?? sgn[side] * 0.12, wyaw: rr.yaw + (o.yaw ?? sgn[side] * 0.12), heel: o.heel ?? 0, swingHeel: o.swingHeel ?? 0, pivot: !!o.pivot, arcH: o.arcH }); };
  for (const s of ['left', 'right']) mk(s, -100, 0.5, sgn[s] * 0.13, 0, 0, { mid: 0 });
  const last = { left: -10, right: -10 }; const cur = (s) => ev[s][ev[s].length - 1];
  const dev = (s, k, w) => { const r = rootBase(k + 0.72 + 0.65); const [tx, tz] = lw(r, sgn[s] * w, 0); const c = cur(s); return Math.hypot(c.wx - tx, c.wz - tz) + 0.25 * Math.abs(((r.yaw + sgn[s] * 0.12 - c.wyaw + PI) % TAU + TAU) % TAU - PI); };
  for (let k = 0; k < NB + 2; k++) {
    if (inSpin(k)) continue; const m = modeAt(k); const j = k % 8;
    if (m === 'touch' && !isWalk(k)) {
      const wide = 0.38, close = 0.12; const L = j % 4 < 2;
      if (j % 2 === 0) { mk(L ? 'left' : 'right', k + 0.6, 0.6, (L ? 1 : -1) * wide, 0, 0, { heel: 0 }); mk(L ? 'right' : 'left', k + 0.9, 0.7, (L ? -1 : 1) * 0.10, 0, 0, { heel: 0.55 }); last.left = last.right = k; }
      else { mk(L ? 'right' : 'left', k + 0.6, 0.6, (L ? -1 : 1) * close, 0, 0, { heel: 0 }); last.left = last.right = k; }
      continue;
    }
    if (m === 'march') { const s = k % 2 ? 'right' : 'left'; mk(s, k + 0.75, 0.75, sgn[s] * 0.14, 0.03, 0, { arcH: 0.17 }); last[s] = k; continue; }
    if (m === 'kick' && (j === 2 || j === 6)) { mk(j === 2 ? 'left' : 'right', k + 0.45, 0.45, (j === 2 ? 1 : -1) * 0.1, 0.5, 0.26, { heel: -0.35, arcH: 0 }); continue; }
    if (m === 'kick' && (j === 3 || j === 7)) { mk(j === 3 ? 'left' : 'right', k + 0.7, 0.5, (j === 3 ? 1 : -1) * 0.14, 0.02, 0, {}); continue; }
    if (m === 'kick') { const s = j % 2 ? 'right' : 'left'; mk(s, k + 0.7, 0.7, sgn[s] * 0.14, 0.02, 0, { arcH: 0.1 }); continue; }
    const w = m === 'walk' ? 0.11 : 0.13, thr = m === 'walk' ? 0.2 : 0.13;
    const dl = dev('left', k, w), dr = dev('right', k, w); const s = dl >= dr ? 'left' : 'right'; const d = Math.max(dl, dr);
    if (d > thr && k - last[s] >= (m === 'walk' ? 1.5 : 1.1) && (m === 'walk' || k - Math.min(last.left, last.right) >= 0)) { mk(s, k + 0.72, 0.72, sgn[s] * w, 0, 0, { swingHeel: m === 'walk' ? 0.55 : 0.2, heel: 0 }); last[s] = k; }
  }
  for (const [s0, d, dir] of SPINS) {
    const r0 = rootBase(s0), r1 = rootBase(s0 + d);
    // support foot (right) pivots on the ball, free foot (left) goes passe
    const rs = { x: r0.x, z: r0.z, yaw: r0.yaw };
    ev.right.push({ b: s0 - 0.1, dur: 0.6, wx: lw(rs, -0.03, 0.02)[0], wz: lw(rs, -0.03, 0.02)[1], wy: groundY(r0.x, r0.z), yawOff: -0.1, wyaw: r0.yaw, heel: 0.95, swingHeel: 0, pivot: true });
    ev.left.push({ b: s0 - 0.1, dur: 0.7, wx: lw(rs, 0.02, 0.1)[0], wz: lw(rs, 0.02, 0.1)[1], wy: groundY(r0.x, r0.z) + 0.3, yawOff: 0.5, wyaw: r0.yaw, heel: -0.1, swingHeel: 0, pivot: true, arcH: 0 });
    const re = { x: r1.x, z: r1.z, yaw: r1.yaw };
    ev.left.push({ b: s0 + d + 0.35, dur: 0.5, wx: lw(re, 0.13, 0)[0], wz: lw(re, 0.13, 0)[1], wy: groundY(r1.x, r1.z), yawOff: 0.12, wyaw: r1.yaw + 0.12, heel: 0, swingHeel: 0, pivot: false });
    ev.right.push({ b: s0 + d + 0.9, dur: 0.5, wx: lw(re, -0.13, 0)[0], wz: lw(re, -0.13, 0)[1], wy: groundY(r1.x, r1.z), yawOff: -0.12, wyaw: r1.yaw - 0.12, heel: 0, swingHeel: 0, pivot: false });
  }
  for (const s of ['left', 'right']) ev[s].sort((a, b) => a.b - b.b);
  return ev;
}
function footAt(E, b) {
  let lo = 0, hi = E.length - 1, idx = 0; while (lo <= hi) { const m = (lo + hi) >> 1; if (E[m].b <= b) { idx = m; lo = m + 1; } else hi = m - 1; }
  const pose = (e) => ({ x: e.wx, z: e.wz, y: e.wy, yaw: e.pivot ? yawFull(b) + e.yawOff : e.wyaw, heel: e.heel });
  const prev = E[idx], next = E[idx + 1]; const pw = pose(prev); if (!next) return pw;
  const st = next.b - next.dur; if (b <= st) return pw;
  const u = Math.min(1, (b - st) / next.dur), nw = pose(next), e = ss(u);
  const dist = Math.hypot(nw.x - pw.x, nw.z - pw.z); const arc = (next.arcH ?? Math.min(0.2, 0.03 + dist * 0.22)) * Math.sin(PI * u);
  return { x: lerp(pw.x, nw.x, e), z: lerp(pw.z, nw.z, e), y: lerp(pw.y, nw.y, e) + arc, yaw: angLerp(pw.yaw, nw.yaw, e), heel: lerp(pw.heel, nw.heel, e) + (next.swingHeel || 0) * Math.pow(1 - u, 1.5) };
}

// ---------------------------------------------------------------- arm poses & phrases
const AP = {
  relax: { el: -62, az: 12, elb: 22, fg: 0.3, wf: -6 }, down: { el: -74, az: 5, elb: 8, fg: 0.35 }, out: { el: 2, az: 0, elb: 3, fg: 0.08 }, outS: { el: -20, az: 4, elb: 14, fg: 0.15, wf: 6 },
  outUp: { el: 35, az: 0, elb: 10, fg: 0.1 }, up: { el: 70, az: 0, elb: 8, fg: 0.05 }, reach: { el: 92, az: 6, elb: 2, fg: 0, wf: -12 }, front: { el: 4, az: 84, elb: 8, fg: 0.12 },
  frontLow: { el: -30, az: 55, elb: 30, fg: 0.15 }, chest: { el: -22, az: 60, elb: 122, fg: 0.22, wf: -14, tw: 12 }, cheek: { el: 34, az: 34, elb: 128, fg: 0.2, wf: -8, tw: -10 },
  point: { el: 10, az: 86, elb: 4, fg: 0.8 }, wave: { el: 50, az: 18, elb: 66, fg: 0.05, wave: 1 }, cross: { el: -16, az: 78, elb: 126, fg: 0.12, tw: 25 }, hold: { el: -48, az: 30, elb: 52, fg: 0.25, wf: -8 },
  hip: { el: -52, az: -20, elb: 104, fg: 0.2, wf: 14, tw: -15 }, diagUp: { el: 62, az: 20, elb: 12, fg: 0.08 }, sweepL: { el: -8, az: -35, elb: 6, fg: 0.05 }, salute: { el: 38, az: 46, elb: 112, fg: 0.3 },
};
const R = 'hip.roll', SR = 'sp.roll', NR = 'neck.roll', SP = 'sp.pitch', NP = 'neck.pitch', HX = 'hip.x', SY = 'sp.yaw', HY = 'hip.yaw', NY = 'neck.yaw';
const PH = {
  calm: [[0, 'relax', 'relax', {}], [3, 'outS', 'relax', { [R]: 2, [SR]: -1, [NR]: 3 }], [6, 'relax', 'outS', { [R]: -2, [SR]: 1, [NR]: -3 }]],
  open: [[0, 'relax', 'relax', {}], [2, 'out', 'out', { [SP]: -5 }], [4.5, 'outUp', 'outUp', { [SP]: -9, [NP]: -8 }], [7, 'out', 'out', { [SP]: -3 }]],
  heart: [[0, 'out', 'out', {}], [2, 'chest', 'chest', { [NR]: 7, [SP]: 3 }], [5, 'chest', 'chest', { [NR]: 7 }], [7, 'frontLow', 'frontLow', {}]],
  wave: [[0, 'relax', 'wave', { [NR]: -5 }], [2, 'down', 'wave', { [NR]: -6, [R]: 3 }], [4, 'wave', 'relax', { [NR]: 6, [R]: -3 }], [6, 'wave', 'wave', { [NR]: 0 }]],
  point: [[0, 'relax', 'front', {}], [1, 'relax', 'point', { [SY]: 6 }], [2, 'front', 'point', { [SY]: 8 }], [3.5, 'point', 'front', { [SY]: -6 }], [5, 'out', 'point', { [R]: 4 }], [6.5, 'relax', 'cheek', { [NR]: 8 }]],
  diag: [[0, 'diagUp', 'down', { [R]: 5, [SR]: -7, [NR]: 6 }], [2, 'down', 'diagUp', { [R]: -5, [SR]: 7, [NR]: -6 }], [4, 'diagUp', 'down', { [R]: 5, [SR]: -7, [NR]: 6 }], [6, 'out', 'outUp', { [R]: -3, [SR]: 4 }]],
  hips: [[0, 'hip', 'hip', { [R]: 5, [HX]: 0.05 }], [1, 'hip', 'hip', { [R]: -5, [HX]: -0.05 }], [2, 'hip', 'hip', { [R]: 5, [HX]: 0.05 }], [3, 'hip', 'hip', { [R]: -5, [HX]: -0.05 }], [4, 'hip', 'relax', { [R]: 5, [HX]: 0.05 }], [5, 'relax', 'hip', { [R]: -5, [HX]: -0.05 }], [6.5, 'hold', 'hold', { [R]: 3 }]],
  ear: [[0, 'cheek', 'relax', { [NR]: 8 }], [3, 'cheek', 'relax', { [NR]: 10, [SR]: -3 }], [5, 'relax', 'cheek', { [NR]: -8 }], [7, 'relax', 'relax', {}]],
  sweep: [[0, 'sweepL', 'up', { [SR]: -8, [SP]: 2 }], [2, 'outUp', 'sweepL', { [SR]: 8 }], [4, 'up', 'up', { [SP]: -9, [NP]: -7 }], [6, 'out', 'out', { [SP]: -2 }]],
  reach: [[0, 'out', 'out', {}], [1, 'up', 'up', { [SP]: -10, [NP]: -8 }], [3, 'reach', 'reach', { [SP]: -12, [NP]: -10 }], [5, 'outUp', 'outUp', { [SP]: -3 }], [6.5, 'chest', 'chest', { [NR]: 6 }]],
  walkA: [[0, 'relax', 'relax', {}], [4, 'outS', 'relax', { [NR]: 3 }], [7, 'relax', 'outS', { [NR]: -3 }]],
  walkB: [[0, 'relax', 'chest', { [NR]: 4 }], [4, 'relax', 'chest', { [NR]: 6 }], [7, 'outS', 'relax', {}]],
  openW: [[0, 'outS', 'outS', {}], [4, 'out', 'outS', { [SP]: -4 }], [7, 'outS', 'outS', {}]],
  walkC: [[0, 'down', 'down', {}], [7, 'relax', 'relax', {}]],
  heartWalk: [[0, 'chest', 'relax', { [NR]: 5 }], [4, 'chest', 'chest', { [NR]: 6 }], [7, 'outS', 'relax', {}]],
};
const MIRROR = new Set([R, SR, NR, SY, HY, NY, HX]);
const BLOCKS = (() => {
  const a = []; const set = (p, n, m = false) => { a[p] = [n, m]; };
  [0, 1, 2, 3].forEach((p) => set(p, 'calm')); set(4, 'open'); set(5, 'heart');
  ['wave', 'heart', 'point', 'diag', 'hips', 'ear', 'calm'].forEach((n, i) => set(6 + i, n, i % 2 === 1));
  const walkSeq = ['walkA', 'walkB', 'openW', 'heartWalk'];
  for (let p = 13; p <= 26; p++) set(p, walkSeq[p % 4], p % 2 === 0);
  set(27, 'ear');
  ['reach', 'diag', 'sweep', 'point', 'heart', 'hips', 'open', 'wave', 'reach', 'diag'].forEach((n, i) => set(28 + i, n, i % 2 === 1));
  set(38, 'calm'); for (let p = 39; p <= 45; p++) set(p, walkSeq[p % 4], p % 2 === 1);
  set(46, 'open'); set(47, 'calm'); set(48, 'ear', true);
  for (let p = 49; p <= 58; p++) set(p, walkSeq[p % 4], p % 2 === 0);
  set(59, 'open'); ['reach', 'sweep', 'diag', 'point', 'heart'].forEach((n, i) => set(60 + i, n, i % 2 === 1)); set(65, 'calm');
  for (let p = 66; p <= 68; p++) set(p, 'walkC'); set(69, 'walkC'); set(70, 'open'); set(71, 'calm');
  return a;
})();
const armKeys = { L: [], R: [] }; const bodyKeys = [];
for (let p = 0; p < BLOCKS.length; p++) { const [n, m] = BLOCKS[p]; for (const [lb, l, r, body] of PH[n]) { const b = p * 8 + lb; const bd = {}; for (const k in body) bd[k] = m && MIRROR.has(k) ? -body[k] : body[k]; armKeys.L.push([b, m ? r : l]); armKeys.R.push([b, m ? l : r]); bodyKeys.push([b, bd]); } }
const lerpDict = (A, B, u, keys) => { const o = {}; for (const k of keys) o[k] = lerp(A[k] || 0, B[k] || 0, u); return o; };
const BKEYS = [R, SR, NR, SP, NP, HX, SY, HY, NY];
const ARMK = ['el', 'az', 'elb', 'fg', 'wf', 'tw', 'wr', 'wy', 'fr'];
const seekKeys = (K, b) => { let lo = 0, hi = K.length - 1, i = 0; while (lo <= hi) { const m = (lo + hi) >> 1; if (K[m][0] <= b) { i = m; lo = m + 1; } else hi = m - 1; } return i; };
function easeSeg(u, len) { const e1 = ss(u), e2 = 1 - Math.pow(1 - u, 2.2); return len <= 1.6 ? lerp(e1, e2, 0.6) : lerp(e1, e2, 0.35); }
function armAt(side, b) {
  const K = armKeys[side]; const i = seekKeys(K, b); const k0 = K[i], k1 = K[Math.min(i + 1, K.length - 1)];
  const len = Math.max(0.001, k1[0] - k0[0]); const u = k1 === k0 ? 0 : easeSeg(clamp((b - k0[0]) / len, 0, 1), len);
  return { ...lerpDict(AP[k0[1]], AP[k1[1]], u, ARMK), wave: lerp(AP[k0[1]].wave || 0, AP[k1[1]].wave || 0, u) };
}
function bodyAt(b) { const i = seekKeys(bodyKeys, b); const k0 = bodyKeys[i], k1 = bodyKeys[Math.min(i + 1, bodyKeys.length - 1)]; const len = Math.max(0.001, k1[0] - k0[0]); const u = k1 === k0 ? 0 : ss(clamp((b - k0[0]) / len, 0, 1)); return lerpDict(k0[1], k1[1], u, BKEYS); }

// ---------------------------------------------------------------- camera templates
const TPL = {
  wide: { r: [11, 16], h: [1.8, 3.2], ly: [1.4, 2.4], fov: [36, 40], az: [-35, 35], d: { r: -2.5, az: 8 } },
  full: { r: [5.5, 7.5], h: [0.9, 1.7], ly: [0.95, 1.15], fov: [32, 36], az: [-40, 40], d: { az: 14 } },
  med: { r: [3.0, 4.0], h: [1.1, 1.5], ly: [1.25, 1.4], fov: [30, 34], az: [-35, 35], d: { r: -0.5 } },
  close: { r: [1.55, 2.1], h: [1.5, 1.7], ly: [1.55, 1.62], fov: [24, 28], az: [-28, 28], d: { r: -0.25, az: 6 } },
  low: { r: [3.2, 4.6], h: [0.25, 0.5], ly: [1.35, 1.7], fov: [36, 42], az: [-35, 35], d: { h: 0.3 } },
  orbit: { r: [4.2, 5.4], h: [1.1, 1.8], ly: [1.2, 1.35], fov: [30, 34], az: [-60, 60], d: { az: 70 } },
  crane: { r: [9, 12], h: [8, 12], ly: [1.0, 1.3], fov: [34, 38], az: [-25, 25], d: { h: -7, r: -3 } },
  detail: { r: [1.9, 2.6], h: [0.35, 0.6], ly: [0.3, 0.5], fov: [30, 34], az: [-45, 45], d: { az: 12 } },
  palace: { r: [8, 11], h: [1.2, 2.0], ly: [3.0, 6.0], fov: [42, 46], az: [-30, 30], d: { az: -10 } },
  follow: { r: [3.6, 4.8], h: [1.5, 1.9], ly: [1.35, 1.7], fov: [32, 36], az: [165, 195], d: { r: 0.8 }, ahead: 20 },
  lead: { r: [3.0, 4.0], h: [1.2, 1.6], ly: [1.3, 1.5], fov: [30, 34], az: [-12, 12], d: {} },
  profile: { r: [3.5, 4.5], h: [1.0, 1.5], ly: [1.2, 1.4], fov: [30, 34], az: [75, 100], d: { az: 6 } },
};
const POOLS = {
  verse: { t: ['full', 'med', 'close', 'low', 'palace', 'orbit', 'med', 'detail', 'wide', 'close'], l: [8, 8, 4, 8, 12, 8, 4] },
  walk: { t: ['follow', 'lead', 'profile', 'follow', 'low', 'lead', 'crane', 'profile', 'detail', 'follow'], l: [8, 8, 12, 8, 4, 8, 12] },
  chorus: { t: ['wide', 'full', 'low', 'orbit', 'close', 'med', 'crane', 'palace', 'close', 'full'], l: [4, 4, 8, 4, 8, 4, 8] },
  indoor: { t: ['med', 'close', 'orbit', 'full', 'low', 'close'], l: [8, 8, 12, 8] },
};
const CHAPTERS = [[48, 104, 'verse'], [104, 216, 'walk'], [216, 246, 'verse'], [246, 306, 'chorus'], [306, 360, 'walk'], [360, 416, 'indoor'], [416, 470, 'walk'], [470, 514, 'chorus'], [514, 556, 'walk']];
function buildShots() {
  const rng = mulberry(4242); const S = []; const rr = (a) => lerp(a[0], a[1], rng());
  S.push({ abs: true, b0: 0, b1: 15, p0: [-70, 42, 95], p1: [-14, 14, 26], l0: [40, 95, -600], l1: [24, 38, -300], f0: 40, f1: 36 });
  S.push({ b0: 15, b1: 27, az: [PI + 0.4, PI + 0.15], r: [3.2, 2.6], h: [1.7, 1.8], ly: [4.5, 4.5], fov: [30, 30], ahead: 40 });
  S.push({ b0: 27, b1: 40, az: [80 * PI / 180, 95 * PI / 180], r: [2.6, 2.3], h: [1.5, 1.55], ly: [1.55, 1.58], fov: [26, 26], ahead: 0 });
  S.push({ b0: 40, b1: 48, az: [0.2, 0.05], r: [2.0, 1.5], h: [1.55, 1.58], ly: [1.58, 1.6], fov: [25, 23], ahead: 0 });
  for (const [c0, c1, pool] of CHAPTERS) {
    const P = POOLS[pool === 'walk' ? 'walk' : pool]; let b = c0, last = '', n = 0;
    while (b < c1 - 0.01) { let len = P.l[Math.floor(rng() * P.l.length)]; if (c1 - b - len < 4) len = c1 - b; let tn; do { tn = P.t[Math.floor(rng() * P.t.length)]; } while (tn === last && P.t.length > 1); if (n === 0 && pool === 'walk') tn = 'follow'; last = tn; n++;
      const T = TPL[tn]; const flip = rng() < 0.5 ? -1 : 1; const az0 = (rr(T.az)) * PI / 180, d = T.d; const r0 = rr(T.r), h0 = rr(T.h);
      S.push({ b0: b, b1: b + len, tpl: tn, az: [az0, az0 + flip * (d.az || 0) * PI / 180 * (len / 8)], r: [r0, Math.max(1.2, r0 + (d.r || 0) * (len / 8))], h: [h0, Math.max(0.2, h0 + (d.h || 0) * (len / 8))], ly: [rr(T.ly), rr(T.ly)], fov: [rr(T.fov), rr(T.fov)], ahead: T.ahead || 0 }); b += len; }
  }
  S.push({ b0: 556, b1: 600, az: [PI, PI], r: [4, 17], h: [1.8, 11], ly: [1.7, 20], fov: [34, 38], ahead: 25, ahead1: 140 });
  return S;
}

// ---------------------------------------------------------------- director / state
export function createDirector(groundY, voc) {
  const feet = buildFeet(groundY); const shots = buildShots(); const rng = mulberry(99);
  const blinks = []; for (let t = 2.5; t < DURATION; t += 2.6 + rng() * 3.4) blinks.push(Math.round(t * FPS));
  const gSmooth = (b) => { let s = 0; for (let i = -4; i <= 4; i++) { const r = rootBase(b + i * 0.25); s += groundY(r.x, r.z); } return s / 9; };
  let maxSpeed = 0; for (let b = 0; b < NB; b += 1) { const a = rootBase(b), c = rootBase(b + 1); maxSpeed = Math.max(maxSpeed, Math.hypot(a.x - c.x, a.z - c.z)); }
  function cameraAt(b, D, yawRef) {
    let s = shots[shots.length - 1]; for (const x of shots) if (b >= x.b0 && b < x.b1) { s = x; break; }
    const u = ss((b - s.b0) / (s.b1 - s.b0)); const L = (a) => lerp(a[0], a[1], u);
    let pos, look, fov = L(s.fov || [s.f0, s.f1]);
    if (s.abs) { pos = [L([s.p0[0], s.p1[0]]), L([s.p0[1], s.p1[1]]), L([s.p0[2], s.p1[2]])]; look = [L([s.l0[0], s.l1[0]]), L([s.l0[1], s.l1[1]]), L([s.l0[2], s.l1[2]])]; }
    else { const az = L(s.az), r = L(s.r), h = L(s.h), ly = L(s.ly); const a = yawRef + az; pos = [D.x + Math.sin(a) * r, D.y + h, D.z + Math.cos(a) * r];
      const ahead = s.ahead1 !== undefined ? L([s.ahead, s.ahead1]) : s.ahead; const dx = D.x - pos[0], dz = D.z - pos[2], dl = Math.hypot(dx, dz) || 1; look = [D.x + dx / dl * ahead, D.y + ly, D.z + dz / dl * ahead]; }
    const t = b * 60 / BPM; const n = (f, k) => Math.sin(t * f + k) * 0.6 + Math.sin(t * f * 2.3 + k * 3) * 0.4;
    pos[0] += n(1.3, 1) * 0.012; pos[1] += n(1.1, 2) * 0.012; look[0] += n(0.9, 4) * 0.02; look[1] += n(0.8, 5) * 0.02;
    return { pos, look, fov, roll: n(0.7, 7) * 0.004, shot: s };
  }
  function state(f) {
    const t = f / FPS, b = beatOf(t); const rb = rootBase(b); const yaw = rb.yaw + spinExtra(b);
    const gy = gSmooth(b); const D = { x: rb.x, y: gy, z: rb.z };
    const cam = cameraAt(b, D, rb.yaw);
    const c = {}; const w = walkW(b);
    const mode = modeAt(Math.floor(b));
    // body groove
    const bobAmp = w > 0.5 ? 0.02 : mode === 'march' ? 0.045 : mode === 'touch' ? 0.032 : mode === 'bounce' ? 0.035 : mode === 'kick' ? 0.04 : 0.008;
    const phase = w > 0.5 ? 0.72 : 0;
    const bob = (0.5 + 0.5 * Math.cos(TAU * (w > 0.5 ? (b - phase) : b))); const bobH = w > 0.5 ? 0.5 + 0.5 * Math.cos(PI * 2 * (b - phase)) : bob;
    c['hip.y'] = gy - 0.035 - bobAmp * bobH;
    const bd = bodyAt(b); for (const k of BKEYS) c[k] = bd[k] || 0;
    const sway = Math.sin(PI * b / 2); const energetic = mode === 'march' || mode === 'touch' || mode === 'kick';
    c['hip.roll'] += (energetic ? 3.5 : 1.2) * sway; c['sp.roll'] += -(energetic ? 2.5 : 0.8) * sway; c['neck.roll'] += (energetic ? 2 : 0.8) * sway;
    c['hip.x'] += (mode === 'touch' ? 0.05 : 0.012) * sway; c['neck.pitch'] += 2 * Math.sin(TAU * b) * (energetic ? 1 : 0.3);
    c['sp.pitch'] += 2.5 * bobH * (energetic ? 1 : 0.3);
    // walking swing
    const sw = Math.sin(PI * (b - 0.72)); c['hip.yaw'] += 5 * sw * w; c['sp.yaw'] += -7 * sw * w; c['hip.roll'] += 2 * Math.cos(PI * (b - 0.72)) * w;
    // arms
    for (const [side, key] of [['L', 'aL'], ['R', 'aR']]) { const a = armAt(side, b); for (const k of ARMK) c[key + '.' + k] = a[k] || 0;
      if (a.wave) { c[key + '.wr'] += Math.sin(b * TAU) * 14 * a.wave; c[key + '.elb'] += Math.sin(b * TAU) * 5 * a.wave; c[key + '.wy'] += Math.sin(b * TAU + 1) * 10 * a.wave; }
      const sg = side === 'L' ? 1 : -1; c[key + '.az'] += sg * 11 * sw * w * -1; c[key + '.el'] += energetic ? 4 * Math.sin(TAU * b + (side === 'L' ? 0 : PI)) : 0; c[key + '.wf'] += 5 * Math.sin(TAU * b * 0.5 + (side === 'L' ? 0 : 1)); }
    c['cL.up'] = 2 + 3 * (1 - ss((c['aL.el'] + 20) / 60)) * 0 + Math.max(0, c['aL.el']) * 0.12; c['cR.up'] = 2 + Math.max(0, c['aR.el']) * 0.12;
    // spin pose: arms in
    const se = (() => { for (const [s0, d] of SPINS) if (b > s0 - 0.5 && b < s0 + d + 0.5) return ss((b - (s0 - 0.5)) / 0.5) * (1 - ss((b - (s0 + d)) / 0.5)); return 0; })();
    if (se > 0) { for (const key of ['aL', 'aR']) { c[key + '.el'] = lerp(c[key + '.el'], 78, se); c[key + '.az'] = lerp(c[key + '.az'], 0, se); c[key + '.elb'] = lerp(c[key + '.elb'], 40, se); } c['hip.y'] -= 0.03 * se; }
    // head looks at camera
    const cx = cam.pos[0] - D.x, cz = cam.pos[2] - D.z; const lx = cx * Math.cos(yaw) - cz * Math.sin(yaw), lz = cx * Math.sin(yaw) + cz * Math.cos(yaw);
    const ang = Math.atan2(lx, lz) * 180 / PI; const wlook = 1 - ss((Math.abs(ang) - 55) / 45);
    c['neck.yaw'] += clamp(ang * 0.5, -38, 38) * wlook * (w > 0.5 ? 0.5 : 1);
    const dist = Math.hypot(cx, cz); c['neck.pitch'] += clamp(Math.atan2(cam.pos[1] - (D.y + 1.6), dist) * 180 / PI * -0.25, -8, 10) * 0;
    c['f.eyeX'] = clamp(ang * 0.5, -12, 12) * wlook * 0.6; c['f.eyeY'] = clamp(Math.atan2(D.y + 1.62 - cam.pos[1], dist) * 180 / PI, -10, 10) * wlook * 0.6;
    // face: lip sync (vocal stem) with 1 frame anticipation
    const fi = Math.min(voc.energy.length - 3, f + 1); const E = (voc.energy[fi] * 0.5 + voc.energy[fi - 1] * 0.25 + voc.energy[fi + 1] * 0.25);
    const gate = ss((E - 0.06) / 0.14); const f1 = voc.f1[fi], f2 = voc.f2[fi];
    const open = Math.min(1.05, Math.pow(E, 0.75) * 1.45) * gate; const vow = clamp((f1 - 480) / 420, -0.35, 0.45);
    c['f.jaw'] = clamp(open * (0.78 + vow), 0, 1.1); c['f.wide'] = clamp((f2 - 1550) / 700, -0.6, 1) * gate; c['f.pucker'] = clamp((1250 - f2) / 450, 0, 1) * gate * 0.8;
    c['f.smile'] = 0.35 + 0.25 * (mode === 'march' || mode === 'kick' ? 1 : 0) + 0.2 * Math.sin(b * 0.7) * 0.5; c['f.browL'] = 0.4 + gate * E * 0.8; c['f.browR'] = 0.4 + gate * E * 0.8;
    let bl = 0; for (const bf of blinks) { const d = f - bf; if (d >= 0 && d < 6) bl = [0.3, 0.9, 1, 0.9, 0.5, 0.15][d]; } c['f.blink'] = bl;
    c.phStiff = 0.2;
    const fL = footAt(feet.left, b), fR = footAt(feet.right, b);
    return { c, feet: { left: fL, right: fR }, root: { x: rb.x, z: rb.z, yaw }, cam, D, b, t, maxSpeed };
  }
  return { state, maxSpeed, shots };
}
