// Meiko character: skinned XPS model, FK/IK rig, facial rig, spring physics.
import * as THREE from 'three';

const D2R = Math.PI / 180;
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const _q = new THREE.Quaternion(), _m = new THREE.Matrix4(), _e = new THREE.Euler();
const loader = new THREE.TextureLoader();
const texCache = {}; const pending = [];
export const texturesReady = () => Promise.all(pending);
function getTex(name, srgb) {
  const k = name + (srgb ? '_s' : '_l');
  if (texCache[k]) return texCache[k];
  let res; pending.push(new Promise((r) => (res = r)));
  const t = loader.load('/assets/tex/' + name, () => res(), undefined, () => res());
  t.flipY = false; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 4;
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  return (texCache[k] = t);
}

export const S = 0.74; // model scale -> metres
export const OPTS = { flipWinding: false, mirrorX: false };

export async function loadCharacter(envMap) {
  const J = await (await fetch('/assets/model.json')).json();
  const info = await (await fetch('/assets/texinfo.json')).json();
  const buf = await (await fetch('/assets/model.bin')).arrayBuffer();
  const group = new THREE.Group();
  const model = new THREE.Group(); group.add(model);
  const bones = J.bones.map((b) => { const o = new THREE.Bone(); o.name = b.n; return o; });
  const restWorld = J.bones.map((b) => V(...b.pos));
  const restLocal = [];
  J.bones.forEach((b, i) => {
    const o = bones[i];
    if (b.p >= 0) { const pp = J.bones[b.p].pos; o.position.set(b.pos[0] - pp[0], b.pos[1] - pp[1], b.pos[2] - pp[2]); bones[b.p].add(o); }
    else { o.position.set(...b.pos); model.add(o); }
    restLocal.push(o.position.clone());
  });
  model.updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton(bones);
  const byName = {}; bones.forEach((b, i) => (byName[b.name] = i));
  const meshes = [];
  for (const m of J.meshes) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, m.pos, m.nv * 3), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(buf, m.nrm, m.nv * 3), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(buf, m.uv, m.nv * 2), 2));
    g.setAttribute('skinIndex', new THREE.BufferAttribute(new Uint16Array(buf, m.bi, m.nv * 4), 4));
    g.setAttribute('skinWeight', new THREE.BufferAttribute(new Float32Array(buf, m.bw, m.nv * 4), 4));
    const idx = new Uint32Array(buf, m.idx, m.nf * 3).slice();
    if (!OPTS.flipWinding) { for (let i = 0; i < idx.length; i += 3) { const t = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = t; } }
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const nm = m.name.toLowerCase();
    const T = m.tex;
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.0, envMap, envMapIntensity: 0.9 });
    if (T[0]) mat.map = getTex(T[0], true);
    const isSkin = /face|body|mouth/.test(nm) && !/belt/.test(nm);
    const isMetal = /metal|crown/.test(nm);
    const isHair = /hair/.test(nm);
    if (T[1] && !/^meiko_lightmap/.test(T[1])) { mat.aoMap = getTex(T[1], false); mat.aoMapIntensity = isSkin ? 0.7 : 0.9; }
    if (T[2] && !/^meiko_normal\.png/.test(T[2])) { mat.normalMap = getTex(T[2], false); mat.normalScale.set(0.8, -0.8); }
    if (isMetal) { mat.metalness = 0.85; mat.roughness = 0.3; }
    if (isHair) { mat.roughness = 0.52; mat.envMapIntensity = 0.45; }
    if (isSkin) { mat.envMapIntensity = 0.5; mat.roughness = 0.62; mat.emissive = new THREE.Color(0xff9a8a); mat.emissiveMap = mat.map; mat.emissiveIntensity = 0.1; }
    if (/boots|gloves|stockings|belts|cuffs/.test(nm)) mat.roughness = 0.4;
    const ti = info[T[0]] || [0, 0];
    const isOverlay = /eyedet|brows|folds|lashes/.test(nm);
    if (ti[0] > 0.01 || isOverlay) {
      mat.alphaTest = 0.3; mat.alphaToCoverage = true; mat.side = THREE.DoubleSide;
      if (/eyedet|folds/.test(nm)) { mat.transparent = true; mat.alphaTest = 0.01; mat.depthWrite = false; mat.alphaToCoverage = false; mat.polygonOffset = true; mat.polygonOffsetFactor = -2; }
    }
    if (/feathers|frills|skirt|hair|shirt|cuffs|boots/.test(nm)) mat.side = THREE.DoubleSide;
    const sm = new THREE.SkinnedMesh(g, mat);
    sm.name = m.name; sm.frustumCulled = false; sm.castShadow = !isOverlay; sm.receiveShadow = !isOverlay;
    sm.bind(skeleton, new THREE.Matrix4());
    if (isOverlay) sm.renderOrder = 6;
    model.add(sm); meshes.push(sm);
  }
  return new Rig(group, model, bones, byName, restWorld, restLocal, meshes);
}

class Rig {
  constructor(group, model, bones, byName, restWorld, restLocal, meshes) {
    Object.assign(this, { group, model, bones, byName, restWorld, restLocal, meshes });
    this.B = (n) => bones[byName[n]];
    group.scale.setScalar(S);
    this.legs = {};
    for (const s of ['left', 'right']) {
      const t = byName[`leg ${s} thigh`], k = byName[`leg ${s} knee`], a = byName[`leg ${s} ankle`], to = byName[`leg ${s} toes`];
      this.legs[s] = { t, k, a, to, L1: restWorld[t].distanceTo(restWorld[k]), L2: restWorld[k].distanceTo(restWorld[a]),
        d0t: restWorld[k].clone().sub(restWorld[t]).normalize(), d0s: restWorld[a].clone().sub(restWorld[k]).normalize(),
        ankleRel: restWorld[a].clone().sub(restWorld[to]), ballRest: restWorld[to].clone() };
    }
    this.initPhysics();
  }
  rot(name, rx, ry, rz, order = 'XYZ') {
    const i = this.byName[name]; if (i === undefined) return;
    _e.set(rx * D2R, ry * D2R, rz * D2R, order); this.bones[i].quaternion.setFromEuler(_e);
  }
  restFeet() {
    const f = {};
    for (const s of ['left', 'right']) { const b = this.legs[s].ballRest; f[s] = { x: b.x * S, y: 0, z: b.z * S, yaw: 0, heel: 0 }; }
    return f;
  }
  // ---- physics -----------------------------------------------------------
  initPhysics() {
    const isP = (n) => /^(skirt|hair back|hair front|hair top|leg ribbon|hair feathers)/.test(n);
    const phys = []; this.bones.forEach((b, i) => { if (isP(b.name)) phys.push(i); });
    const pset = new Set(phys);
    const depth = (i) => { let d = 0; let p = this.bones[i].parent; while (p && p.isBone) { d++; p = p.parent; } return d; };
    phys.sort((a, b) => depth(a) - depth(b));
    this.phys = phys.map((i) => {
      const b = this.bones[i]; const pi = this.bones.indexOf(b.parent);
      const kids = b.children.filter((c) => c.isBone && pset.has(this.bones.indexOf(c)));
      return { i, pi, parentPhys: pset.has(pi), kid: kids.length ? this.bones.indexOf(kids[0]) : -1,
        p: V(), prev: V(), init: false, qFinal: new THREE.Quaternion() };
    });
    this.physMap = {}; this.phys.forEach((o) => (this.physMap[o.i] = o));
  }
  stepPhysics(dt, k) {
    const tgt = {}, tq = {};
    for (const o of this.phys) { tgt[o.i] = this.bones[o.i].getWorldPosition(V()); tq[o.i] = this.bones[o.i].getWorldQuaternion(new THREE.Quaternion()); }
    const parentFK = (o) => (o.parentPhys ? tgt[o.pi] : this.bones[o.pi].getWorldPosition(V()));
    const sub = 3, h = dt / sub;
    for (const o of this.phys) { o.rest = tgt[o.i].distanceTo(parentFK(o)); if (!o.init) { o.p.copy(tgt[o.i]); o.prev.copy(o.p); o.init = true; } }
    for (let s = 0; s < sub; s++) {
      for (const o of this.phys) {
        if (!o.parentPhys) { o.prev.copy(o.p); o.p.copy(tgt[o.i]); continue; }
        const vel = o.p.clone().sub(o.prev).multiplyScalar(k.damp);
        o.prev.copy(o.p); o.p.add(vel); o.p.y -= k.grav * h * h * 0.5;
        o.p.lerp(tgt[o.i], k.stiff);
        const pp = this.physMap[o.pi].p; const d = o.p.clone().sub(pp); if (d.lengthSq() < 1e-12) d.set(0, -1, 0);
        d.setLength(o.rest); o.p.copy(pp).add(d);
      }
    }
    for (const o of this.phys) {
      const pq = o.parentPhys ? this.physMap[o.pi].qFinal : this.bones[o.pi].getWorldQuaternion(new THREE.Quaternion());
      if (o.kid < 0) { o.qFinal.copy(pq).multiply(this.bones[o.i].quaternion); continue; }
      const c = this.physMap[o.kid];
      const fkDir = tgt[o.kid].clone().sub(tgt[o.i]).normalize();
      const curDir = c.p.clone().sub(o.p).normalize();
      _q.setFromUnitVectors(fkDir, curDir);
      o.qFinal.copy(_q).multiply(tq[o.i]);
      this.bones[o.i].quaternion.copy(pq.clone().invert().multiply(o.qFinal));
    }
  }
  // ---- IK ---------------------------------------------------------------
  solveLeg(side, f, pelvisYaw) {
    const L = this.legs[side]; const tb = this.bones[L.t], kb = this.bones[L.k], ab = this.bones[L.a];
    const hip = tb.getWorldPosition(V());
    const yaw = f.yaw, heel = f.heel || 0;
    const qFoot = new THREE.Quaternion().setFromEuler(new THREE.Euler(heel, yaw, 0, 'YXZ'));
    const rel = L.ankleRel.clone().applyQuaternion(qFoot);
    const target = V(f.x / S, L.ballRest.y + f.y / S, f.z / S).add(rel);
    const d = target.clone().sub(hip); let len = d.length();
    len = Math.min((L.L1 + L.L2) * 0.9995, Math.max(Math.abs(L.L1 - L.L2) + 0.02, len)); d.setLength(len);
    const dir = d.clone().normalize();
    const a = (L.L1 * L.L1 - L.L2 * L.L2 + len * len) / (2 * len);
    const hh = Math.sqrt(Math.max(0, L.L1 * L.L1 - a * a));
    const fwd = V(Math.sin(yaw), 0, Math.cos(yaw)).lerp(V(Math.sin(pelvisYaw), 0, Math.cos(pelvisYaw)), 0.4);
    const pole = fwd.add(V(side === 'left' ? 0.18 : -0.18, 0, 0)).normalize();
    pole.sub(dir.clone().multiplyScalar(pole.dot(dir))).normalize();
    const knee = hip.clone().add(dir.clone().multiplyScalar(a)).add(pole.clone().multiplyScalar(hh));
    const basis = (dv, pv) => {
      const y = dv.clone().negate(); const z = pv.clone().sub(y.clone().multiplyScalar(pv.dot(y))).normalize();
      const x = new THREE.Vector3().crossVectors(y, z); return new THREE.Quaternion().setFromRotationMatrix(_m.makeBasis(x, y, z));
    };
    const rest = V(0, 0, 1);
    const qT = basis(knee.clone().sub(hip).normalize(), pole).multiply(basis(L.d0t, rest).invert());
    const shinDir = target.clone().sub(knee).normalize();
    const poleS = pole.clone().sub(shinDir.clone().multiplyScalar(pole.dot(shinDir))).normalize();
    const qS = basis(shinDir, poleS).multiply(basis(L.d0s, rest).invert());
    const pq = tb.parent.getWorldQuaternion(new THREE.Quaternion());
    tb.quaternion.copy(pq.invert().multiply(qT));
    kb.quaternion.copy(qT.clone().invert().multiply(qS));
    ab.quaternion.copy(qS.clone().invert().multiply(qFoot));
    this.model.updateMatrixWorld(true);
  }
  // ---- full pose: c = channels (deg / m), feet = {left,right}, root = {x,z,yaw} ----
  apply(c, feet, root, dt = 1 / 24) {
    const g = (k) => c[k] || 0;
    this.group.scale.setScalar(1);
    this.bones.forEach((b, i) => { b.quaternion.identity(); b.position.copy(this.restLocal[i]); });
    const ground = this.B('root ground'); ground.position.set(root.x / S, 0, root.z / S);
    ground.quaternion.setFromAxisAngle(V(0, 1, 0), root.yaw);
    const hi = this.byName['root hips'], rl = this.restLocal[hi];
    this.bones[hi].position.set(rl.x + g('hip.x') / S, rl.y + g('hip.y') / S, rl.z + g('hip.z') / S);
    this.rot('root hips', g('hip.pitch'), g('hip.yaw'), -g('hip.roll'), 'YXZ');
    const sp = [0.3, 0.35, 0.35];
    ['lower', 'middle', 'upper'].forEach((n, i) => this.rot('spine ' + n, g('sp.pitch') * sp[i], g('sp.yaw') * sp[i], -g('sp.roll') * sp[i], 'YXZ'));
    this.rot('head neck lower', g('neck.pitch') * 0.4, g('neck.yaw') * 0.4, -g('neck.roll') * 0.4, 'YXZ');
    this.rot('head neck upper', g('neck.pitch') * 0.6, g('neck.yaw') * 0.6, -g('neck.roll') * 0.6, 'YXZ');
    for (const [s, sn, key] of [[1, 'left', 'aL'], [-1, 'right', 'aR']]) {
      this.rot(`collar ${sn}`, 0, 0, s * g(`c${key[1]}.up`));
      const tw = g(key + '.tw');
      this.rot(`arm ${sn} shoulder 2`, s * tw, -s * g(key + '.az'), s * g(key + '.el'), 'YZX');
      this.rot(`arm ${sn} elbow`, 0, -s * g(key + '.elb'), 0);
      const fr = g(key + '.fr');
      this.rot(`arm ${sn} lower 1`, s * fr * 0.33, 0, 0); this.rot(`arm ${sn} lower 2`, s * fr * 0.66, 0, 0);
      this.rot(`arm ${sn} wrist`, s * (fr + g(key + '.wr')), s * g(key + '.wy'), s * g(key + '.wf'), 'XYZ');
      const cur = g(key + '.fg');
      [[2, 1], [3, 1.05], [4, 1.0], [5, 0.95]].forEach(([n, m]) => ['a', 'b', 'c'].forEach((l, li) => this.rot(`arm ${sn} finger ${n}${l}`, 0, 0, -s * cur * m * (li === 0 ? 55 : li === 1 ? 70 : 45))));
      ['a', 'b', 'c'].forEach((l, li) => this.rot(`arm ${sn} finger 1${l}`, 0, s * cur * 25, -s * cur * (li === 0 ? 15 : 35)));
    }
    this.model.updateMatrixWorld(true);
    const pyaw = root.yaw + g('hip.yaw') * D2R;
    for (const sn of ['left', 'right']) this.solveLeg(sn, feet[sn], pyaw);
    this.face(c);
    this.model.updateMatrixWorld(true);
    this.stepPhysics(dt, { stiff: c.phStiff ?? 0.2, damp: 0.92, grav: 4.0 });
    this.group.scale.setScalar(S);
  }
  face(c) {
    const g = (k) => c[k] || 0;
    const jaw = g('f.jaw'), wide = g('f.wide'), pk = g('f.pucker'), sm = g('f.smile'), bl = g('f.blink');
    this.rot('head jaw', jaw * 14, 0, 0);
    for (const sn of ['left', 'right']) {
      const s = sn === 'left' ? 1 : -1;
      const mc = this.B(`head mouth corner ${sn}`);
      if (mc) { mc.position.x += s * (wide * 0.006 - pk * 0.007 + sm * 0.004); mc.position.y += sm * 0.004 - jaw * 0.002; mc.position.z += pk * 0.004; }
      for (const n of [1, 2, 3]) { this.rot(`head eyelid upper ${sn} ${n}`, bl * 22, 0, 0); this.rot(`head eyelid lower ${sn} ${n}`, -bl * 8, 0, 0); }
      this.rot(`head eyeball ${sn}`, g('f.eyeY'), g('f.eyeX'), 0);
      const bb = g(sn === 'left' ? 'f.browL' : 'f.browR');
      for (const n of [1, 2, 3]) { const b = this.B(`head eyebrow ${sn} ${n}`); if (b) b.position.y += bb * 0.004; }
      const lu = this.B(`head lip upper ${sn}`); if (lu) lu.position.y += jaw * 0.002 + wide * 0.001;
      const ll = this.B(`head lip lower ${sn} 1`); if (ll) ll.position.x += s * wide * 0.003;
    }
    const um = this.B('head lip upper middle'); if (um) um.position.y += jaw * 0.002;
  }
}
