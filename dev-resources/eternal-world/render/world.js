// "Aurelia" — the sky city: plaza, skybridge, garden, rotunda, stairs, overlook, city skyline, palace, sky & time-of-day.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const TAU = Math.PI * 2;
export function mulberry(a) { return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const C = (h) => new THREE.Color(h);
const lerp = (a, b, t) => a + (b - a) * t;

function canvasTex(w, h, draw, o = {}) {
  const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
  if (o.srgb !== false) t.colorSpace = THREE.SRGBColorSpace; return t;
}
const lathe = (pts, seg = 32) => new THREE.LatheGeometry(pts.map((p) => new THREE.Vector2(p[0], p[1])), seg);

// ------------------------------------------------------------------ time of day
const TOD = {
  dawn:   { top: '#41549c', mid: '#e29ab8', hor: '#ffcfa2', sun: [0.75, 0.10, -0.62], sunCol: '#ffc99a', sunI: 1.9, hemi: 0.5, fog: 0.0008, exp: 0.95, bloom: 0.35, win: 0.5, star: 0.15, cloud: '#ffd9e0', cloudAmt: 0.45, env: 0.9, grade: [1.04, 0.98, 1.02] },
  day:    { top: '#2c78e0', mid: '#72b8f4', hor: '#d4ecff', sun: [0.42, 0.66, -0.40], sunCol: '#fff3df', sunI: 2.5, hemi: 0.6, fog: 0.0006, exp: 0.8, bloom: 0.2, win: 0.0, star: 0.0, cloud: '#ffffff', cloudAmt: 0.5, env: 1.0, grade: [1.0, 1.0, 1.02] },
  golden: { top: '#3d68b8', mid: '#f2a98c', hor: '#ffd69c', sun: [-0.72, 0.17, -0.34], sunCol: '#ffb36e', sunI: 2.4, hemi: 0.5, fog: 0.0008, exp: 0.9, bloom: 0.4, win: 0.25, star: 0.0, cloud: '#ffd2b0', cloudAmt: 0.5, env: 0.95, grade: [1.06, 0.98, 0.94] },
  dusk:   { top: '#241f66', mid: '#b3569c', hor: '#ff9c7e', sun: [-0.82, 0.035, -0.5], sunCol: '#ff8a72', sunI: 1.3, hemi: 0.45, fog: 0.0008, exp: 1.05, bloom: 0.6, win: 0.95, star: 0.35, cloud: '#ff9fb4', cloudAmt: 0.5, env: 0.85, grade: [1.05, 0.96, 1.05] },
  night:  { top: '#050a22', mid: '#151b52', hor: '#43408a', sun: [0.30, 0.52, -0.80], sunCol: '#9db4ff', sunI: 0.9, hemi: 0.35, fog: 0.0006, exp: 1.2, bloom: 0.8, win: 1.7, star: 1.0, cloud: '#5a5aa0', cloudAmt: 0.35, env: 0.8, grade: [0.96, 0.98, 1.08] },
};
export const TOD_KEYS = [[0, 'dawn'], [16, 'dawn'], [26, 'day'], [128, 'day'], [140, 'golden'], [163, 'golden'], [172, 'dusk'], [205, 'dusk'], [218, 'night'], [260, 'night']];
export function todAt(t) {
  let i = 0; while (i < TOD_KEYS.length - 2 && t > TOD_KEYS[i + 1][0]) i++;
  const [t0, a] = TOD_KEYS[i], [t1, b] = TOD_KEYS[i + 1];
  let u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0))); u = u * u * (3 - 2 * u);
  return { a, b, u, near: u < 0.5 ? a : b };
}

const skyMat = () => new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, fog: false,
  uniforms: { top: { value: new THREE.Color() }, mid: { value: new THREE.Color() }, hor: { value: new THREE.Color() }, sunDir: { value: new THREE.Vector3(0, 1, 0) }, sunCol: { value: new THREE.Color() }, cloudCol: { value: new THREE.Color() }, time: { value: 0 }, stars: { value: 0 }, cloudAmt: { value: 0.5 } },
  vertexShader: 'varying vec3 vDir; void main(){ vDir=normalize(position); gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',
  fragmentShader: `varying vec3 vDir; uniform vec3 top,mid,hor,sunDir,sunCol,cloudCol; uniform float time,stars,cloudAmt;
  float hash(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
  float noise(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y); }
  float fbm(vec2 p){ float a=.5,s=0.; for(int i=0;i<5;i++){ s+=a*noise(p); p=p*2.03+vec2(17.1,9.2); a*=.5; } return s; }
  void main(){ vec3 d=normalize(vDir); float h=d.y;
    vec3 col=mix(hor,mid,smoothstep(0.0,0.22,h)); col=mix(col,top,smoothstep(0.18,0.75,h));
    col=mix(col,hor*0.9,smoothstep(0.0,-0.12,h));
    float sd=max(dot(d,normalize(sunDir)),0.);
    col+=sunCol*(pow(sd,1400.)*60.+pow(sd,60.)*0.9+pow(sd,10.)*0.28+pow(sd,2.)*0.06);
    if(h>0.0){ vec2 uv=d.xz/(h+0.10)*0.9+vec2(time*0.006,time*0.002); float c=fbm(uv*1.7)*0.65+fbm(uv*4.1+3.)*0.35; float cm=smoothstep(1.0-cloudAmt,1.0-cloudAmt+0.3,c);
      float lit=0.65+0.6*pow(sd,3.)+0.25*fbm(uv*1.7+vec2(0.12,0.08))*0.0; vec3 cc=cloudCol*lit+sunCol*pow(sd,6.)*0.5;
      col=mix(col,cc,cm*smoothstep(0.0,0.12,h)*0.92); }
    if(stars>0.0&&h>0.02){ vec2 sp=d.xz/(h+0.3)*90.; float s=step(0.9965,hash(floor(sp))); float tw=0.6+0.4*sin(time*2.+hash(floor(sp))*40.); col+=vec3(1.0,0.95,0.9)*s*tw*stars*smoothstep(0.05,0.3,h)*1.5; }
    gl_FragColor=vec4(col,1.); }`,
});

export async function buildWorld(renderer, scene) {
  const rnd = mulberry(20260);
  const W = { materials: {}, anim: [] };
  // ---------------------------------------------------------------- textures & materials
  const facade = canvasTex(512, 512, (g, w, h) => {
    g.fillStyle = '#f2ede7'; g.fillRect(0, 0, w, h);
    for (let r = 0; r < 2; r++) { const y = r * h / 2, fh = h / 2;
      g.fillStyle = '#e4dcd4'; g.fillRect(0, y, w, fh * 0.26);
      const gr = g.createLinearGradient(0, y + fh * 0.3, 0, y + fh * 0.92); gr.addColorStop(0, '#a8d8f6'); gr.addColorStop(0.5, '#4a7aa8'); gr.addColorStop(1, '#1f3a5c');
      g.fillStyle = gr; g.fillRect(0, y + fh * 0.3, w, fh * 0.62);
      g.fillStyle = '#fbfbfb'; for (let b = 0; b <= 4; b++) g.fillRect(b * w / 4 - 3, y + fh * 0.3, 6, fh * 0.62);
      g.fillStyle = r ? '#ff5c7c' : '#46c3d8'; g.fillRect(0, y + fh * 0.265, w, 5); g.fillStyle = 'rgba(255,255,255,.35)'; g.fillRect(0, y + fh * 0.3, w, 5); }
  });
  const facadeLit = canvasTex(512, 512, (g, w, h) => {
    g.fillStyle = '#000'; g.fillRect(0, 0, w, h); const r2 = mulberry(5);
    for (let r = 0; r < 2; r++) for (let b = 0; b < 4; b++) if (r2() < 0.62) { g.fillStyle = r2() < 0.8 ? '#ffd8a0' : '#ffb2d4'; g.fillRect(b * w / 4 + 6, r * h / 2 + h / 2 * 0.32, w / 4 - 12, h / 2 * 0.58); }
  });
  const M = W.materials;
  M.facade = new THREE.MeshStandardMaterial({ map: facade, emissiveMap: facadeLit, emissive: C('#ffffff'), emissiveIntensity: 0, roughness: 0.35, metalness: 0.1 });
  M.trim = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.32, metalness: 0.25 });
  M.white = new THREE.MeshStandardMaterial({ color: '#e4e0db', roughness: 0.42, metalness: 0.05 });
  M.pink = new THREE.MeshStandardMaterial({ color: '#ff7fb0', roughness: 0.32, metalness: 0.2, emissive: C('#ff3d8f'), emissiveIntensity: 0.0 });
  M.gold = new THREE.MeshStandardMaterial({ color: '#ffd27a', roughness: 0.22, metalness: 1.0 });
  [M.white, M.pink, M.gold, M.trim].forEach((m) => (m.side = THREE.DoubleSide));
  M.glass = new THREE.MeshStandardMaterial({ color: '#b5e3ff', roughness: 0.04, metalness: 0.0, transparent: true, opacity: 0.28, envMapIntensity: 1.6, side: THREE.DoubleSide, depthWrite: false });
  M.red = new THREE.MeshStandardMaterial({ color: '#ff3b2f', roughness: 0.45 }); M.yellow = new THREE.MeshStandardMaterial({ color: '#ffc928', roughness: 0.45 }); M.blue = new THREE.MeshStandardMaterial({ color: '#2f6bff', roughness: 0.45 });
  const glow = (c) => { const m = new THREE.MeshBasicMaterial({ color: c, toneMapped: false }); m.color.multiplyScalar(2.6); return m; };
  M.glowCyan = glow('#6ef2ff'); M.glowPink = glow('#ff7ad0'); M.glowGold = glow('#ffe39a'); M.glowWhite = glow('#ffffff');
  const add = (c) => { const m = new THREE.MeshBasicMaterial({ color: c, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, side: THREE.DoubleSide }); m.color.multiplyScalar(1.8); return m; };
  const mk = (geo, mat, x = 0, y = 0, z = 0, o = {}) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); if (o.cast) m.castShadow = true; if (o.recv !== false && o.recv !== 0) m.receiveShadow = !!o.recv; scene.add(m); return m; };

  // ---------------------------------------------------------------- lights / sky
  const sky = new THREE.Mesh(new THREE.SphereGeometry(3500, 48, 24), skyMat()); sky.renderOrder = -10; sky.frustumCulled = false; scene.add(sky);
  W.sky = sky; scene.fog = new THREE.FogExp2('#cfe8ff', 0.0008);
  const sun = new THREE.DirectionalLight('#fff', 3); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -11, right: 11, top: 11, bottom: -11, near: 1, far: 120 }); sun.shadow.camera.updateProjectionMatrix(); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.04;
  scene.add(sun, sun.target); W.sun = sun;
  const hemi = new THREE.HemisphereLight('#bcd8ff', '#ffe6d0', 0.6); scene.add(hemi); W.hemi = hemi;
  const rim = new THREE.DirectionalLight('#ffd0f0', 1.6); scene.add(rim, rim.target); W.rim = rim;
  W.pts = [0, 1].map((i) => { const p = new THREE.PointLight(['#ff7ac8', '#6ee8ff', '#ffc27a'][i], 0, 14, 1.6); scene.add(p); return p; });

  // env maps per anchor
  const pm = new THREE.PMREMGenerator(renderer); W.env = {};
  const envScene = new THREE.Scene(); const envSky = new THREE.Mesh(new THREE.SphereGeometry(100, 32, 16), skyMat()); envScene.add(envSky);
  const applySky = (mat, k, time) => { const T = TOD[k]; const u = mat.uniforms; u.top.value.set(T.top); u.mid.value.set(T.mid); u.hor.value.set(T.hor); u.sunDir.value.set(...T.sun).normalize(); u.sunCol.value.set(T.sunCol); u.cloudCol.value.set(T.cloud); u.stars.value = T.star; u.cloudAmt.value = T.cloudAmt; u.time.value = time; };
  for (const k of Object.keys(TOD)) { applySky(envSky.material, k, 10); W.env[k] = pm.fromScene(envScene, 0.02).texture; }

  // ---------------------------------------------------------------- PLAZA (y=0, r=18)
  const plazaTex = canvasTex(1024, 1024, (g, w, h) => {
    const cx = w / 2, cy = h / 2; g.fillStyle = '#f3efe9'; g.fillRect(0, 0, w, h);
    const ring = (r, wd, col) => { g.strokeStyle = col; g.lineWidth = wd; g.beginPath(); g.arc(cx, cy, r, 0, TAU); g.stroke(); };
    for (let i = 0; i < 24; i++) { g.save(); g.translate(cx, cy); g.rotate(i * TAU / 24); g.fillStyle = i % 2 ? '#eae4dc' : '#f8f5f0'; g.beginPath(); g.moveTo(0, 0); g.arc(0, 0, 500, -TAU / 48, TAU / 48); g.fill(); g.restore(); }
    ring(498, 10, '#d9d1c8'); ring(470, 6, '#ff8fb8'); ring(455, 3, '#ffd27a'); ring(380, 2, '#c9c0b6'); ring(300, 14, '#ff6f9f'); ring(300, 4, '#ffe9c8'); ring(220, 3, '#46c3d8'); ring(140, 20, '#eadfd3'); ring(140, 3, '#ffd27a');
    for (let i = 0; i < 16; i++) { g.save(); g.translate(cx, cy); g.rotate(i * TAU / 16); g.fillStyle = '#ffd27a'; g.beginPath(); g.moveTo(0, -60); g.lineTo(18, -150); g.lineTo(0, -130); g.lineTo(-18, -150); g.fill(); g.restore(); }
    g.fillStyle = '#ff7fb0'; g.beginPath(); g.arc(cx, cy, 38, 0, TAU); g.fill(); g.fillStyle = '#fff'; g.beginPath(); g.arc(cx, cy, 18, 0, TAU); g.fill();
    // red / blue accent wedges (mirror's-edge colour pops)
    g.fillStyle = '#ff3b2f'; g.fillRect(cx - 5, 8, 10, 60); g.fillStyle = '#2f6bff'; g.fillRect(cx - 5, h - 68, 10, 60); g.fillStyle = '#ffc928'; g.fillRect(8, cy - 5, 60, 10); g.fillRect(w - 68, cy - 5, 60, 10);
  });
  const plaza = mk(new THREE.CylinderGeometry(18, 18.6, 1.2, 96).translate(0, -0.6, 0), [M.white, new THREE.MeshStandardMaterial({ map: plazaTex, roughness: 0.22, metalness: 0.08 }), M.white], 0, 0, 0, { recv: 1 });
  // CylinderGeometry groups: 0 side, 1 top, 2 bottom
  plaza.material = [M.white, plaza.material[1], M.white];
  mk(new THREE.TorusGeometry(18.05, 0.14, 12, 128).rotateX(Math.PI / 2), M.glowPink, 0, 0.02, 0);
  mk(new THREE.TorusGeometry(17.2, 0.05, 8, 128).rotateX(Math.PI / 2), M.glowCyan, 0, 0.03, 0);
  mk(lathe([[0, -40], [14, -40], [17, -18], [18.6, -1.2], [0, -1.2]], 64), M.white, 0, 0, 0);
  // rail (glass ring + posts), leaving a gap for the skybridge on -Z
  const railGeo = new THREE.CylinderGeometry(17.7, 17.7, 1.15, 96, 1, true, 0.35, TAU - 0.7).translate(0, 0.6, 0).rotateY(-Math.PI / 2 + 0.0);
  mk(railGeo, M.glass, 0, 0, 0);
  const posts = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.06, 0.06, 1.25, 8), M.white, 48);
  const dm = new THREE.Object3D(); let pi = 0;
  for (let i = 0; i < 64 && pi < 48; i++) { const a = i * TAU / 64; if (Math.abs(Math.atan2(Math.sin(a), Math.cos(a)) + Math.PI / 2) < 0.4) continue; dm.position.set(Math.cos(a) * 17.7, 0.62, Math.sin(a) * 17.7); dm.updateMatrix(); posts.setMatrixAt(pi++, dm.matrix); }
  posts.count = pi; scene.add(posts);
  // pylons with glowing rings
  for (let i = 0; i < 8; i++) { const a = i * TAU / 8 + TAU / 16; const x = Math.cos(a) * 15.5, z = Math.sin(a) * 15.5;
    const p = mk(lathe([[0.5, 0], [0.55, 0.3], [0.32, 0.5], [0.22, 6], [0.3, 6.4], [0.12, 6.6]], 16), M.white, x, 0, z, { cast: 1, recv: 0 });
    mk(new THREE.TorusGeometry(0.9, 0.05, 8, 40).rotateX(Math.PI / 2), i % 2 ? M.glowCyan : M.glowPink, x, 3.5, z); mk(new THREE.SphereGeometry(0.22, 12, 12), M.glowWhite, x, 6.75, z);
    const r2 = mk(new THREE.TorusGeometry(0.9, 0.05, 8, 40).rotateX(Math.PI / 2), M.glowGold, x, 5.0, z); W.anim.push((t) => { r2.position.y = 5 + Math.sin(t * 1.5 + i) * 0.4; }); }
  // holographic emblem rings above the plaza (PSO-style)
  W.holo = new THREE.Group(); W.holo.position.set(0, 9, 0); scene.add(W.holo);
  [[8, 0.05, '#6ef2ff', 0.0], [10, 0.04, '#ff7ad0', 0.3], [12.5, 0.06, '#ffe39a', -0.2]].forEach(([r, tb, c, tilt], i) => {
    const arcs = new THREE.Group(); for (let k = 0; k < 4; k++) { const a = new THREE.Mesh(new THREE.TorusGeometry(r, tb, 8, 64, 1.1), add(c)); a.rotation.z = k * Math.PI / 2; arcs.add(a); } arcs.rotation.x = Math.PI / 2 + tilt; W.holo.add(arcs); W.anim.push((t) => { arcs.rotation.z = t * (0.25 + i * 0.12) * (i % 2 ? -1 : 1); }); });

  // ---------------------------------------------------------------- SKYBRIDGE (z -17 .. -58)
  const deckTex = canvasTex(256, 512, (g, w, h) => { g.fillStyle = '#f1ede8'; g.fillRect(0, 0, w, h); g.fillStyle = '#e1dad2'; for (let i = 0; i < 8; i++) g.fillRect(0, i * 64, w, 3); g.fillStyle = '#ff7fb0'; g.fillRect(w / 2 - 3, 0, 6, h); g.fillStyle = '#ffd27a'; g.fillRect(20, 0, 3, h); g.fillRect(w - 23, 0, 3, h); g.fillStyle = '#ff3b2f'; for (let i = 0; i < 4; i++) g.fillRect(w / 2 - 22, 20 + i * 128, 44, 6); });
  deckTex.repeat.set(1, 3);
  const deck = mk(new THREE.BoxGeometry(9, 1, 42), [M.white, M.white, new THREE.MeshStandardMaterial({ map: deckTex, roughness: 0.25 }), M.white, M.white, M.white], 0, -0.5, -37.5, { recv: 1 });
  mk(new THREE.BoxGeometry(2.4, 40, 2.4), M.white, 0, -20.5, -58);
  mk(new THREE.BoxGeometry(9.6, 0.5, 42).translate(0, -1.25, 0), M.trim, 0, 0, -37.5);
  for (const sx of [-4.5, 4.5]) { mk(new THREE.BoxGeometry(0.1, 1.1, 42), M.glass, sx, 0.55, -37.5); mk(new THREE.BoxGeometry(0.16, 0.08, 42), M.glowCyan, sx, 1.12, -37.5); mk(new THREE.BoxGeometry(0.05, 0.05, 42), sx < 0 ? M.glowPink : M.glowGold, sx * 0.97, -0.05, -37.5); }
  for (let i = 0; i < 6; i++) { const z = -22 - i * 7.2; const arc = mk(new THREE.TorusGeometry(5.2, 0.16, 10, 40, Math.PI), M.white, 0, 0, z, { cast: 1, recv: 0 }); mk(new THREE.TorusGeometry(5.0, 0.04, 6, 40, Math.PI), M.glowCyan, 0, 0, z + 0.05);
    const b = mk(new THREE.PlaneGeometry(1.2, 3.2), i % 3 === 0 ? M.red : i % 3 === 1 ? M.yellow : M.blue, i % 2 ? 4.45 : -4.45, 3.2, z - 0.01); b.material = b.material.clone(); b.material.side = THREE.DoubleSide; b.rotation.y = Math.PI / 2; }

  // ---------------------------------------------------------------- GARDEN (center z=-82, r=24)
  const GZ = -82;
  const lawnTex = canvasTex(512, 512, (g, w, h) => { g.fillStyle = '#5fae6a'; g.fillRect(0, 0, w, h); const r = mulberry(9); for (let i = 0; i < 5000; i++) { g.fillStyle = `hsla(${95 + r() * 40},${40 + r() * 30}%,${35 + r() * 28}%,.35)`; g.fillRect(r() * w, r() * h, 2 + r() * 3, 2 + r() * 4); } });
  lawnTex.repeat.set(6, 6);
  const garden = mk(new THREE.CylinderGeometry(24, 24.6, 1.2, 96).translate(0, -0.6, 0), [M.white, new THREE.MeshStandardMaterial({ map: lawnTex, roughness: 0.9 }), M.white], 0, 0, GZ, { recv: 1 });
  mk(lathe([[0, -40], [14, -40], [22, -14], [24.6, -1.2], [0, -1.2]], 48), M.white, 0, 0, GZ);
  const pathTex = canvasTex(512, 512, (g, w, h) => { g.fillStyle = 'rgba(0,0,0,0)'; g.clearRect(0, 0, w, h); const cx = w / 2; g.strokeStyle = '#efe8df'; g.lineWidth = 34; g.beginPath(); g.arc(cx, cx, 150, 0, TAU); g.stroke(); g.lineWidth = 46; g.beginPath(); g.moveTo(cx, 512); g.lineTo(cx, 360); g.moveTo(cx, 0); g.lineTo(cx, 152); g.stroke(); g.strokeStyle = '#ffc3da'; g.lineWidth = 3; g.beginPath(); g.arc(cx, cx, 133, 0, TAU); g.stroke(); });
  const pathM = new THREE.Mesh(new THREE.PlaneGeometry(48, 48).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ map: pathTex, transparent: true, roughness: 0.3, polygonOffset: true, polygonOffsetFactor: -2 })); pathM.position.set(0, 0.02, GZ); pathM.receiveShadow = true; scene.add(pathM);
  // fountain
  mk(lathe([[0, 0], [5.2, 0], [5.4, 0.2], [5.4, 0.9], [5.1, 0.9], [5.1, 0.35], [1.2, 0.35], [1.0, 0.5], [0.8, 1.6], [1.5, 2.0], [0.4, 2.1], [0.3, 3.0], [0.7, 3.2], [0, 3.3]], 48), M.white, 0, 0, GZ, { cast: 1, recv: 1 });
  mk(new THREE.CylinderGeometry(5.0, 5.0, 0.04, 48).translate(0, 0.62, 0), new THREE.MeshStandardMaterial({ color: '#6fd6ee', roughness: 0.02, metalness: 0.0, transparent: true, opacity: 0.8 }), 0, 0, GZ);
  mk(new THREE.TorusGeometry(5.38, 0.05, 8, 64).rotateX(Math.PI / 2), M.glowPink, 0, 0.92, GZ);
  const jets = new THREE.InstancedMesh(new THREE.SphereGeometry(0.07, 6, 6), add('#bfeeff'), 260); jets.frustumCulled = false; scene.add(jets);
  W.anim.push((t) => { let n = 0; for (let j = 0; j < 13; j++) { const a = j * TAU / 13; for (let k = 0; k < 20; k++) { const u = ((t * 0.55 + k / 20 + j * 0.07) % 1); const r = j === 0 ? 0 : 2.8 * u; const rr = j < 1 ? 0 : 1.2 + 2.6 * u; const y = 3.3 + (j === 0 ? 5 * Math.sin(Math.PI * u) : 2.6 * Math.sin(Math.PI * u) - 1.0 * u); dm.position.set(Math.cos(a) * rr, y, GZ + Math.sin(a) * rr); dm.scale.setScalar(1 - u * 0.4); dm.updateMatrix(); if (n < 260) jets.setMatrixAt(n++, dm.matrix); } } dm.scale.setScalar(1); jets.count = n; jets.instanceMatrix.needsUpdate = true; });
  // foliage: bent leaf cards
  const leafTex = (hue) => canvasTex(256, 256, (g, w, h) => { const r = mulberry(hue | 0); g.clearRect(0, 0, w, h); for (let i = 0; i < 26; i++) { const x = 30 + r() * 196, y = 30 + r() * 196, a = r() * TAU, L = 36 + r() * 30; g.save(); g.translate(x, y); g.rotate(a); const gr = g.createLinearGradient(0, -L, 0, L); const hh = hue + r() * 18 - 9; gr.addColorStop(0, `hsl(${hh},60%,${58 + r() * 14}%)`); gr.addColorStop(1, `hsl(${hh},55%,${28 + r() * 12}%)`); g.fillStyle = gr; g.beginPath(); g.moveTo(0, -L); g.bezierCurveTo(L * 0.55, -L * 0.4, L * 0.5, L * 0.5, 0, L); g.bezierCurveTo(-L * 0.5, L * 0.5, -L * 0.55, -L * 0.4, 0, -L); g.fill(); g.strokeStyle = `hsla(${hh},40%,22%,.5)`; g.lineWidth = 1.2; g.beginPath(); g.moveTo(0, -L); g.lineTo(0, L); g.stroke(); g.restore(); } });
  const cardGeo = new THREE.PlaneGeometry(1, 1, 4, 4); { const p = cardGeo.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i); p.setZ(i, 0.28 * (x * x) - 0.18 * y * y + 0.06 * Math.sin(y * 5)); } cardGeo.computeVertexNormals(); }
  const mkLeaves = (hue, n, name) => new THREE.InstancedMesh(cardGeo, new THREE.MeshStandardMaterial({ map: leafTex(hue), alphaTest: 0.5, alphaToCoverage: true, side: THREE.DoubleSide, roughness: 0.6, color: '#ffffff' }), n);
  const leavesG = mkLeaves(115, 2300), leavesP = mkLeaves(335, 1500); leavesG.castShadow = leavesP.castShadow = true; scene.add(leavesG, leavesP);
  let lg = 0, lp = 0; const trunkMat = new THREE.MeshStandardMaterial({ color: '#6b4a3a', roughness: 0.9 });
  const trees = [];
  for (let i = 0; i < 11; i++) { const a = i * TAU / 11 + 0.3; const R = 17 + (i % 2) * 3.5; trees.push([Math.cos(a) * R, GZ + Math.sin(a) * R, i % 3 === 0 ? 'p' : 'g', 5 + rnd() * 2]); }
  trees.push([-12, 22 * -1 + GZ + 30, 'p', 6.5]);
  for (const [x, z, kind, H] of trees) {
    if (z > GZ + 24.5 || (Math.abs(x) < 6 && z > GZ + 10)) continue;
    const tr = new THREE.CylinderGeometry(0.16, 0.34, H, 10, 6); { const p = tr.attributes.position; for (let i = 0; i < p.count; i++) { const y = p.getY(i) + H / 2; p.setX(i, p.getX(i) + Math.sin(y * 0.7 + x) * 0.25 * y / H); } } tr.translate(0, H / 2, 0);
    mk(tr, trunkMat, x, 0, z, { cast: 1, recv: 1 });
    for (let k = 0; k < 4; k++) { const br = new THREE.CylinderGeometry(0.05, 0.12, 2.2, 6).translate(0, 1.1, 0).rotateZ(((k % 2) ? 1 : -1) * 0.9).rotateY(k * 1.7); mk(br, trunkMat, x, H * (0.55 + 0.1 * k), z, { cast: 1 }); }
    const cnt = kind === 'g' ? 160 : 175; const dmy = new THREE.Object3D();
    for (let k = 0; k < cnt; k++) { const u = rnd() * TAU, v = Math.acos(2 * rnd() - 1), r = 2.6 * Math.cbrt(rnd()); dmy.position.set(x + Math.sin(v) * Math.cos(u) * r * 1.1, H + 0.8 + Math.cos(v) * r * 0.8, z + Math.sin(v) * Math.sin(u) * r * 1.1); dmy.rotation.set(rnd() * TAU, rnd() * TAU, rnd() * TAU); dmy.scale.setScalar(0.85 + rnd() * 0.75); dmy.updateMatrix();
      const tgt = kind === 'g' ? leavesG : leavesP; const idx = kind === 'g' ? lg++ : lp++; if (idx < tgt.instanceMatrix.count) { tgt.setMatrixAt(idx, dmy.matrix); tgt.setColorAt(idx, new THREE.Color().setHSL(0.0, 0.0, 0.8 + rnd() * 0.3)); } } }
  leavesG.count = lg; leavesP.count = lp;
  // grass blades & flowers
  const blade = new THREE.PlaneGeometry(0.1, 0.7, 1, 3); blade.translate(0, 0.35, 0); { const p = blade.attributes.position; for (let i = 0; i < p.count; i++) { const y = p.getY(i); p.setZ(i, y * y * 0.45); p.setX(i, p.getX(i) * (1 - y * 1.1)); } blade.computeVertexNormals(); }
  const grass = new THREE.InstancedMesh(blade, new THREE.MeshStandardMaterial({ color: '#7fd07a', side: THREE.DoubleSide, roughness: 0.7 }), 3200); let gi = 0;
  while (gi < 3200) { const a = rnd() * TAU, r = 6 + 17.4 * Math.sqrt(rnd()); const x = Math.cos(a) * r, z = Math.sin(a) * r; if (Math.abs(x) < 3.2 && z > 0) continue; dm.position.set(x, 0, GZ + z); dm.rotation.set(0, rnd() * TAU, 0); dm.scale.set(1, 0.7 + rnd() * 1.0, 1); dm.updateMatrix(); grass.setMatrixAt(gi, dm.matrix); grass.setColorAt(gi, new THREE.Color().setHSL(0.25 + rnd() * 0.08, 0.5, 0.35 + rnd() * 0.25)); gi++; }
  dm.rotation.set(0, 0, 0); dm.scale.set(1, 1, 1); scene.add(grass);
  const flowers = new THREE.InstancedMesh(new THREE.SphereGeometry(0.09, 6, 5), new THREE.MeshStandardMaterial({ roughness: 0.5, emissive: '#ffffff', emissiveIntensity: 0.12 }), 520);
  for (let i = 0; i < 520; i++) { const a = rnd() * TAU, r = 8 + 15 * Math.sqrt(rnd()); dm.position.set(Math.cos(a) * r, 0.35 + rnd() * 0.2, GZ + Math.sin(a) * r); dm.updateMatrix(); flowers.setMatrixAt(i, dm.matrix); flowers.setColorAt(i, new THREE.Color(['#ff8fbf', '#fff3a0', '#ffffff', '#b9a6ff'][i % 4])); } scene.add(flowers);
  // railing along garden edge (gap north for bridge & south for stairs)
  mk(new THREE.CylinderGeometry(24, 24, 1.0, 96, 1, true, 0.5, TAU - 1.0).translate(0, 0.5, 0).rotateY(Math.PI / 2), M.glass, 0, 0, GZ);

  // ---------------------------------------------------------------- ROTUNDA (interior, center 34,0,-82)
  const RX = 34;
  mk(new THREE.CylinderGeometry(12.5, 12.8, 1.0, 64).translate(0, -0.5, 0), [M.white, new THREE.MeshStandardMaterial({ color: '#f1e3d3', roughness: 0.18, metalness: 0.05 }), M.white], RX, 0, GZ, { recv: 1 });
  mk(lathe([[0, -30], [8, -30], [12, -10], [12.8, -1], [0, -1]], 48), M.white, RX, 0, GZ);
  mk(new THREE.RingGeometry(3.2, 3.4, 64).rotateX(-Math.PI / 2), M.glowGold, RX, 0.02, GZ); mk(new THREE.RingGeometry(8.5, 8.65, 64).rotateX(-Math.PI / 2), M.glowPink, RX, 0.02, GZ);
  for (let i = 0; i < 16; i++) { const a = (i + 0.5) * TAU / 16; const x = RX + Math.cos(a) * 12, z = GZ + Math.sin(a) * 12;
    mk(lathe([[0.55, 0], [0.55, 0.4], [0.38, 0.6], [0.34, 8.4], [0.5, 8.7], [0.62, 9.0]], 14), M.white, x, 0, z, { cast: 1, recv: 0 }); mk(new THREE.TorusGeometry(0.46, 0.05, 6, 20).rotateX(Math.PI / 2), M.glowGold, x, 8.5, z);
    const g = i * TAU / 16; if (Math.abs(g - Math.PI) < 0.01 || Math.abs(g - 1.5 * Math.PI) < 0.01) continue;
    mk(new THREE.BoxGeometry(0.06, 8, 4.4).translate(0, 4, 0).rotateY(-g), M.glass, RX + Math.cos(g) * 12, 0, GZ + Math.sin(g) * 12); }
  const dome = mk(new THREE.SphereGeometry(13.2, 48, 24, 0, TAU, 0, Math.PI / 2).scale(1, 0.62, 1), [M.white], RX, 9.0, GZ, { cast: 1, recv: 1 }); dome.material = new THREE.MeshStandardMaterial({ color: '#faf6f2', roughness: 0.4, side: THREE.DoubleSide });
  mk(new THREE.TorusGeometry(13.1, 0.3, 10, 64).rotateX(Math.PI / 2), M.gold, RX, 9.0, GZ); mk(new THREE.TorusGeometry(7, 0.08, 8, 64).rotateX(Math.PI / 2), M.glowPink, RX, 13.9, GZ); mk(new THREE.TorusGeometry(10, 0.07, 8, 64).rotateX(Math.PI / 2), M.glowCyan, RX, 12.3, GZ);
  W.globe = new THREE.Group(); W.globe.position.set(RX, 3.0, GZ); scene.add(W.globe);
  W.globe.add(new THREE.Mesh(new THREE.IcosahedronGeometry(1.3, 2), Object.assign(add('#8ae9ff'), { wireframe: true })), new THREE.Mesh(new THREE.SphereGeometry(0.55, 24, 16), add('#ffb0e0')));
  [1.9, 2.4].forEach((r, i) => { const t = new THREE.Mesh(new THREE.TorusGeometry(r, 0.03, 6, 64), add(i ? '#ffe39a' : '#6ef2ff')); W.globe.add(t); W.anim.push((tt) => { t.rotation.set(tt * (0.5 + i * 0.3), tt * 0.4, i); }); });
  mk(lathe([[0, 0], [2.4, 0], [2.4, 0.5], [0.6, 0.9], [0.5, 1.8], [0.9, 2.1], [0, 2.1]], 40), M.white, RX, 0, GZ, { cast: 1, recv: 1 });
  for (let i = 0; i < 4; i++) { const a = i * TAU / 4 + 0.78; mk(new THREE.TorusGeometry(5.8, 0.28, 8, 24, 0.9).rotateX(Math.PI / 2).rotateY(a), new THREE.MeshStandardMaterial({ color: '#ffb3cf', roughness: 0.5 }), RX, 0.3, GZ, { cast: 1 }); }
  W.rotLights = [new THREE.PointLight('#ffc27a', 0, 26, 1.2), new THREE.PointLight('#ff9ad0', 0, 22, 1.4)]; W.rotLights[0].position.set(RX, 6.5, GZ); W.rotLights[1].position.set(RX, 1.4, GZ); scene.add(...W.rotLights);

  // ---------------------------------------------------------------- STAIRS + OVERLOOK (north of the rotunda, x=34)
  const SX = 34, STZ = -96, OZ = -126, OY = -2.38;
  const stepM = new THREE.MeshStandardMaterial({ color: '#f4f0ea', roughness: 0.3 });
  for (let k = 0; k < 14; k++) { const top = -0.17 * (k + 1); mk(new THREE.BoxGeometry(16, 3, 0.9).translate(0, top - 1.5, 0), stepM, SX, 0, STZ - 0.45 - 0.9 * k, { recv: 1 }); mk(new THREE.BoxGeometry(16, 0.04, 0.05), k % 2 ? M.glowPink : M.glowCyan, SX, top + 0.02, STZ - 0.9 * (k + 1)); }
  for (const sx of [-8.3, 8.3]) { const wall = mk(new THREE.BoxGeometry(0.6, 1.2, 13).translate(0, 0.6, 0), M.white, SX + sx, -1.2, STZ - 6.3, { cast: 1 }); wall.rotation.x = Math.atan2(2.38, 12.6); mk(new THREE.BoxGeometry(0.1, 0.1, 13.2), M.glowGold, SX + sx, -1.2 + 1.2, STZ - 6.3).rotation.x = Math.atan2(2.38, 12.6); }
  mk(new THREE.CylinderGeometry(24, 24.6, 1.4, 96).translate(0, -0.7, 0), [M.white, new THREE.MeshStandardMaterial({ map: plazaTex, roughness: 0.2 }), M.white], SX, OY, OZ, { recv: 1 });
  mk(lathe([[0, -50], [12, -50], [22, -14], [24.6, -1.4], [0, -1.4]], 48), M.white, SX, OY, OZ);
  mk(new THREE.CylinderGeometry(23.6, 23.6, 1.1, 96, 1, true, Math.PI * 0.62, TAU - Math.PI * 1.24).translate(0, 0.55, 0), M.glass, SX, OY, OZ);
  mk(new THREE.TorusGeometry(23.6, 0.12, 8, 96, TAU - 1.0).rotateX(Math.PI / 2), M.gold, SX, OY + 1.12, OZ);
  for (let i = 0; i < 2; i++) { const x = SX + (i ? 11 : -11); const z = OZ - 12; mk(lathe([[0.9, 0], [0.9, 0.6], [0.5, 1.0], [0.38, 7], [0.7, 7.5], [0.2, 8.5]], 16), M.white, x, OY, z, { cast: 1 }); mk(new THREE.OctahedronGeometry(0.7), add(i ? '#ff7ad0' : '#6ef2ff'), x, OY + 9.4, z); }

  // ---------------------------------------------------------------- CITY
  const arch = [];
  const body = (geoFn) => geoFn();
  const uvScale = (g, ur, vr) => { const uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * ur, uv.getY(i) * vr); return g; };
  const cyl = (rt, rb, h, seg = 24) => uvScale(new THREE.CylinderGeometry(rt, rb, h, seg, 1, true).translate(0, h / 2, 0), Math.max(2, Math.round(TAU * rb / 12)), h / 7.2);
  const ringG = (r, y, t = 0.5) => new THREE.TorusGeometry(r, t, 8, 36).rotateX(Math.PI / 2).translate(0, y, 0);
  const cap = (r, y, hgt = 0.6) => new THREE.SphereGeometry(r, 24, 12, 0, TAU, 0, Math.PI / 2).scale(1, hgt, 1).translate(0, y, 0);
  const A = (name, H, bodyParts, trimParts) => arch.push({ name, H, body: mergeGeometries(bodyParts.map((g) => g.index ? g.toNonIndexed() : g)), trim: mergeGeometries(trimParts.map((g) => g.index ? g.toNonIndexed() : g)) });
  A('tower', 150, [cyl(8, 9, 150)], [ringG(9.2, 2, 0.8), ringG(8.4, 60, 0.5), ringG(8.2, 110, 0.5), ringG(8.2, 149, 0.9), cap(8, 150, 0.8), new THREE.CylinderGeometry(0.2, 0.5, 30, 8).translate(0, 163, 0), new THREE.SphereGeometry(1.0, 10, 8).translate(0, 179, 0)]);
  A('capsule', 60, [cyl(18, 18, 38, 36), uvScale(new THREE.SphereGeometry(18, 36, 16, 0, TAU, 0, Math.PI / 2).translate(0, 38, 0), 6, 2)], [ringG(18.3, 1, 0.9), ringG(18.2, 38, 0.8), ringG(18.2, 20, 0.35), new THREE.CylinderGeometry(0.15, 0.3, 12, 8).translate(0, 62, 0), new THREE.SphereGeometry(0.8, 10, 8).translate(0, 69, 0)]);
  A('stack', 110, [cyl(15, 15, 40), cyl(11, 11, 40).translate(0, 40, 0), cyl(7, 7, 30).translate(0, 80, 0)], [ringG(15.3, 40, 1), ringG(11.3, 80, 1), ringG(7.3, 110, 1), cap(7, 110, 0.9), new THREE.CylinderGeometry(0.15, 0.4, 20, 8).translate(0, 125, 0)]);
  A('needle', 200, [uvScale(new THREE.CylinderGeometry(1.6, 5.5, 200, 20, 1, true).translate(0, 100, 0), 3, 28)], [new THREE.TorusGeometry(10, 0.5, 8, 48).rotateX(Math.PI / 2).translate(0, 150, 0), new THREE.TorusGeometry(7, 0.35, 8, 48).rotateX(Math.PI / 2 + 0.4).translate(0, 170, 0), new THREE.SphereGeometry(2.2, 12, 10).translate(0, 203, 0), ringG(5.7, 1, 0.8)]);
  A('pod', 120, [cyl(2.6, 3.2, 80), uvScale(new THREE.SphereGeometry(14, 32, 20).translate(0, 94, 0), 6, 3)], [new THREE.TorusGeometry(19, 0.7, 8, 48).rotateX(Math.PI / 2 - 0.3).translate(0, 94, 0), ringG(3.5, 2, 0.6), new THREE.CylinderGeometry(0.15, 0.4, 14, 6).translate(0, 116, 0)]);
  A('slab', 90, [uvScale(new THREE.BoxGeometry(18, 90, 12).translate(0, 45, 0), 2.2, 12)], [new THREE.BoxGeometry(19, 1.4, 13).translate(0, 90, 0), new THREE.BoxGeometry(19, 1.2, 13).translate(0, 1, 0), new THREE.BoxGeometry(10, 2, 7).translate(0, 92, 0)]);
  const facadeInst = arch.map((a, i) => ({ a, count: 0, mats: [] }));
  const COUNT = [64, 26, 24, 40, 16, 30]; const bodyMeshes = [], trimMeshes = [];
  arch.forEach((a, i) => { const bm = new THREE.InstancedMesh(a.body, M.facade, COUNT[i]); const tm = new THREE.InstancedMesh(a.trim, M.trim, COUNT[i]); bm.frustumCulled = tm.frustumCulled = false; bodyMeshes.push(bm); trimMeshes.push(tm); scene.add(bm, tm); });
  const cnt = arch.map(() => 0);
  const keepOut = (x, z) => (x * x + z * z < 34 * 34) || (Math.abs(x) < 14 && z < 22 && z > -62) || ((x * x + (z - GZ) * (z - GZ)) < 36 * 36) || (((x - RX) ** 2 + (z - GZ) ** 2) < 24 * 24) || (Math.abs(x - 34) < 38 && z < -90 && z > -165);
  const tints = ['#ffffff', '#fff5ea', '#ffe8f2', '#eaf6ff', '#fffadc', '#ffffff'];
  const trimTints = ['#ffffff', '#ffd8e8', '#ffe7a8', '#c9f3ff', '#ffffff', '#ffb8cf'];
  let tries = 0;
  while (tries++ < 6000) {
    const a = rnd() * TAU, R = 28 + Math.pow(rnd(), 0.8) * 760; const x = Math.cos(a) * R, z = Math.sin(a) * R - 30;
    if (z < -300 && Math.abs(x - 40) < 330 && z > -820) continue; // palace island clearing
    const k = Math.floor(rnd() * arch.length); const ar = arch[k]; if (cnt[k] >= COUNT[k]) continue;
    const near = keepOut(x, z) || R < 48; const sy = 0.7 + rnd() * 0.7; const sxz = 0.7 + rnd() * 0.8;
    let topY = near ? -10 - rnd() * 70 : (R < 140 ? -50 + rnd() * 80 : -30 + rnd() * 190);
    if (keepOut(x, z) && (R < 60)) topY = Math.min(topY, -12);
    dm.position.set(x, topY - ar.H * sy, z); dm.rotation.set(0, rnd() * TAU, 0); dm.scale.set(sxz, sy, sxz); dm.updateMatrix();
    bodyMeshes[k].setMatrixAt(cnt[k], dm.matrix); trimMeshes[k].setMatrixAt(cnt[k], dm.matrix);
    bodyMeshes[k].setColorAt(cnt[k], new THREE.Color(tints[Math.floor(rnd() * tints.length)])); trimMeshes[k].setColorAt(cnt[k], new THREE.Color(trimTints[Math.floor(rnd() * trimTints.length)])); cnt[k]++;
  }
  dm.rotation.set(0, 0, 0); dm.scale.set(1, 1, 1);
  bodyMeshes.forEach((m, i) => { m.count = cnt[i]; trimMeshes[i].count = cnt[i]; });

  // ---------------------------------------------------------------- PALACE (island at x=40,z=-600)
  const P = new THREE.Group(); P.position.set(40, 6, -600); scene.add(P); W.palace = P;
  const rock = lathe([[0, -190], [40, -170], [110, -110], [170, -50], [200, -14], [212, 0], [0, 0]], 64);
  { const p = rock.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i); const n = Math.sin(x * 0.05 + y * 0.03) * Math.cos(z * 0.06 - y * 0.04) * 9 + Math.sin(x * 0.17 + z * 0.13) * 3; if (y < -5) { const k = 1 + n * 0.012; p.setX(i, x * k); p.setZ(i, z * k); } } rock.computeVertexNormals(); }
  const rockCols = []; { const p = rock.attributes.position; for (let i = 0; i < p.count; i++) { const y = p.getY(i); const c = y > -14 ? new THREE.Color('#79b36b') : new THREE.Color().setHSL(0.07, 0.15, 0.32 + 0.22 * (1 + y / 190)); rockCols.push(c.r, c.g, c.b); } rock.setAttribute('color', new THREE.Float32BufferAttribute(rockCols, 3)); }
  P.add(new THREE.Mesh(rock, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95 })));
  const wm = new THREE.MeshStandardMaterial({ map: facade, emissiveMap: facadeLit, emissive: '#fff', emissiveIntensity: 0, roughness: 0.4, color: '#fff4f6' }); W.palaceWall = wm;
  const pinkRoof = new THREE.MeshStandardMaterial({ color: '#ff80b4', roughness: 0.28, metalness: 0.25, emissive: '#ff2f86', emissiveIntensity: 0 }); W.palaceRoof = pinkRoof;
  const roofProfile = (r, h, flare = 1.25) => { const pts = []; pts.push([r * flare, 0]); for (let i = 1; i <= 14; i++) { const t = i / 14; pts.push([r * (1 - Math.pow(t, 0.8)) * (1 + 0.25 * Math.pow(1 - t, 3) * (flare - 1) * 4) , h * Math.pow(t, 1.5)]); } return pts; };
  const spire = (x, y, z, r, hBody, hRoof, tiers = 1) => { const g = new THREE.Group(); g.position.set(x, y, z); let yy = 0, rr = r;
    for (let t = 0; t < tiers; t++) { const hh = hBody / tiers; const c = new THREE.Mesh(uvScale(new THREE.CylinderGeometry(rr * 0.92, rr, hh, 24, 1, true).translate(0, yy + hh / 2, 0), Math.max(2, Math.round(rr * 2 / 4)), hh / 7.2), wm); g.add(c); const rg = new THREE.Mesh(ringG(rr * 1.02, yy + hh, rr * 0.05), M.gold); g.add(rg); yy += hh; rr *= 0.82; }
    const rf = new THREE.Mesh(lathe(roofProfile(rr * 1.35, hRoof), 28), pinkRoof); rf.position.y = yy; g.add(rf);
    const fin = new THREE.Mesh(new THREE.SphereGeometry(rr * 0.09 + 0.6, 10, 8), M.gold); fin.position.y = yy + hRoof + 0.4; g.add(fin);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.2, hRoof * 0.25 + 2, 6), M.gold); pole.position.y = yy + hRoof + 1.2; g.add(pole);
    P.add(g); return g; };
  // courtyard + walls
  P.add(new THREE.Mesh(new THREE.CylinderGeometry(206, 206, 3, 80).translate(0, -1.5, 0), new THREE.MeshStandardMaterial({ color: '#f2e6e2', roughness: 0.5 })));
  P.add(new THREE.Mesh(lathe([[158, 0], [158, 22], [150, 22], [150, 0]], 80), wm)); P.children[P.children.length - 1].geometry = (() => { const g = new THREE.CylinderGeometry(155, 155, 22, 80, 1, true).translate(0, 11, 0); return uvScale(g, 60, 3); })();
  P.add(new THREE.Mesh(new THREE.TorusGeometry(155, 1.6, 8, 120).rotateX(Math.PI / 2).translate(0, 22.5, 0), M.gold));
  for (let i = 0; i < 10; i++) { const a = i * TAU / 10 + 0.15; spire(Math.cos(a) * 155, 0, Math.sin(a) * 155, 9 + (i % 2) * 2, 55 + (i % 3) * 8, 38 + (i % 2) * 8, 2); }
  for (let i = 0; i < 6; i++) { const a = i * TAU / 6 + 0.5; spire(Math.cos(a) * 92, 0, Math.sin(a) * 92, 15, 92 + (i % 2) * 22, 56, 3); }
  for (let i = 0; i < 4; i++) { const a = i * TAU / 4 + Math.PI / 4; spire(Math.cos(a) * 52, 0, Math.sin(a) * 52, 11, 130 + i * 6, 64, 3); }
  spire(0, 0, 0, 36, 150, 105, 4);
  const crystal = new THREE.Mesh(new THREE.OctahedronGeometry(16, 0).scale(0.6, 1.6, 0.6), add('#ffb4e6')); crystal.position.set(0, 300, 0); P.add(crystal); W.anim.push((t) => { crystal.rotation.y = t * 0.5; crystal.position.y = 300 + Math.sin(t * 0.8) * 3; });
  const halo = (r, tilt, c) => { const m = new THREE.Mesh(new THREE.TorusGeometry(r, 0.7, 8, 96), add(c)); m.position.set(0, 300, 0); m.rotation.x = tilt; P.add(m); W.anim.push((t) => { m.rotation.z = t * 0.2; }); };
  halo(34, Math.PI / 2.2, '#ffd0f0'); halo(46, Math.PI / 1.9, '#9ff0ff');
  const beam = new THREE.Mesh(new THREE.CylinderGeometry(3, 8, 600, 16, 1, true).translate(0, 300, 0), new THREE.MeshBasicMaterial({ color: '#ffc4ea', transparent: true, opacity: 0.2, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, side: THREE.DoubleSide })); P.add(beam); W.palaceBeam = beam;
  // flying buttresses + long approach bridge toward the city
  for (let i = 0; i < 6; i++) { const a = i * TAU / 6 + 0.5; const arc = new THREE.Mesh(new THREE.TorusGeometry(42, 2.2, 8, 24, Math.PI * 0.62), M.white); arc.rotation.set(0, -a, 0); arc.position.set(Math.cos(a) * 66, 108, Math.sin(a) * 66); arc.rotateZ(Math.PI * 0.19); P.add(arc); }
  const br = new THREE.Mesh(new THREE.BoxGeometry(18, 4, 330), M.white); br.position.set(0, -2, 370); P.add(br);
  for (let i = 0; i < 12; i++) { const ar = new THREE.Mesh(new THREE.TorusGeometry(30, 2, 8, 24, Math.PI), M.white); ar.position.set(0, -3, 230 + i * 27); ar.rotation.set(0, 0, Math.PI); ar.rotation.x = Math.PI; P.add(ar); }
  // waterfalls
  const wfMat = new THREE.MeshBasicMaterial({ color: '#d8f6ff', transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false });
  for (let i = 0; i < 9; i++) { const a = i * TAU / 9 + 0.2; const m = new THREE.Mesh(new THREE.PlaneGeometry(14 + (i % 3) * 5, 210).translate(0, -105, 0), wfMat); m.position.set(Math.cos(a) * 205, -4, Math.sin(a) * 205); m.rotation.y = -a + Math.PI / 2; P.add(m); }
  // pink glow sprite behind palace
  const glowTex = canvasTex(256, 256, (g, w, h) => { const gr = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2); gr.addColorStop(0, 'rgba(255,200,235,1)'); gr.addColorStop(0.35, 'rgba(255,150,210,.35)'); gr.addColorStop(1, 'rgba(255,120,200,0)'); g.fillStyle = gr; g.fillRect(0, 0, w, h); });
  const gs = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0.5, toneMapped: false, fog: false })); gs.scale.set(700, 700, 1); gs.position.set(0, 150, -40); P.add(gs); W.palaceGlow = gs;

  // ---------------------------------------------------------------- cloud sea + cloud puffs
  const puffTex = canvasTex(256, 256, (g, w, h) => { const r = mulberry(3); for (let i = 0; i < 40; i++) { const x = w / 2 + (r() - 0.5) * 120, y = h / 2 + (r() - 0.5) * 50, rad = 30 + r() * 40; const gr = g.createRadialGradient(x, y, 0, x, y, rad); gr.addColorStop(0, 'rgba(255,255,255,.55)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.beginPath(); g.arc(x, y, rad, 0, TAU); g.fill(); } });
  W.puffs = []; for (let i = 0; i < 46; i++) { const a = rnd() * TAU, R = 60 + rnd() * 900; const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: puffTex, transparent: true, depthWrite: false, opacity: 0.8, color: '#ffffff', fog: true })); s.position.set(Math.cos(a) * R, -150 + rnd() * 95, Math.sin(a) * R - 100); const sc = 110 + rnd() * 230; s.scale.set(sc, sc * 0.45, 1); scene.add(s); W.puffs.push(s); }
  W.seaMat = new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.0, depthWrite: false });
  W.mist = []; for (let i = 0; i < 18; i++) { const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: puffTex, transparent: true, depthWrite: false, opacity: 0.6, color: '#ffffff', fog: true })); const a = rnd() * TAU, R = 360 + rnd() * 200; s.position.set(40 + Math.cos(a) * R * 0.5, -40 + rnd() * 50, -600 + Math.sin(a) * R * 0.5); const sc = 260 + rnd() * 200; s.scale.set(sc, sc * 0.4, 1); scene.add(s); W.mist.push(s); }

  // ---------------------------------------------------------------- particles
  const petalGeo = new THREE.PlaneGeometry(0.16, 0.1, 2, 1); { const p = petalGeo.attributes.position; for (let i = 0; i < p.count; i++) p.setZ(i, Math.abs(p.getX(i)) * 0.8); }
  W.petals = new THREE.InstancedMesh(petalGeo, new THREE.MeshStandardMaterial({ color: '#ffb7d3', side: THREE.DoubleSide, roughness: 0.5, emissive: '#ff7fb5', emissiveIntensity: 0.25 }), 420); W.petals.frustumCulled = false; scene.add(W.petals);
  const moteTex = canvasTex(64, 64, (g, w, h) => { const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.3, 'rgba(255,240,200,.6)'); gr.addColorStop(1, 'rgba(255,220,180,0)'); g.fillStyle = gr; g.fillRect(0, 0, 64, 64); });
  const motePos = new Float32Array(260 * 3); W.motes = new THREE.Points(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(motePos, 3)), new THREE.PointsMaterial({ map: moteTex, size: 0.32, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, color: '#fff0d8', sizeAttenuation: true })); W.motes.frustumCulled = false; scene.add(W.motes);

  // ---------------------------------------------------------------- per-frame update
  const cA = new THREE.Color(), cB = new THREE.Color();
  const mix = (k1, k2, u, key) => { cA.set(TOD[k1][key]); cB.set(TOD[k2][key]); return cA.clone().lerp(cB, u); };
  const num = (k1, k2, u, key) => lerp(TOD[k1][key], TOD[k2][key], u);
  W.update = (t, focus, camPos) => {
    const { a, b, u, near } = todAt(t); W.tod = { a, b, u, near };
    const su = sky.material.uniforms; su.top.value.copy(mix(a, b, u, 'top')); su.mid.value.copy(mix(a, b, u, 'mid')); su.hor.value.copy(mix(a, b, u, 'hor'));
    const sd = new THREE.Vector3(...TOD[a].sun).lerp(new THREE.Vector3(...TOD[b].sun), u).normalize(); su.sunDir.value.copy(sd); su.sunCol.value.copy(mix(a, b, u, 'sunCol')); su.cloudCol.value.copy(mix(a, b, u, 'cloud'));
    su.stars.value = num(a, b, u, 'star'); su.cloudAmt.value = num(a, b, u, 'cloudAmt'); su.time.value = t; sky.position.copy(camPos);
    scene.fog.color.copy(su.hor.value).multiplyScalar(0.96); scene.fog.density = num(a, b, u, 'fog');
    sun.color.copy(su.sunCol.value); sun.intensity = num(a, b, u, 'sunI'); sun.position.copy(focus).addScaledVector(sd, 60); sun.target.position.copy(focus);
    hemi.intensity = num(a, b, u, 'hemi'); hemi.color.copy(su.top.value).lerp(new THREE.Color('#ffffff'), 0.5); hemi.groundColor.copy(su.hor.value);
    scene.environment = W.env[near]; scene.environmentIntensity = num(a, b, u, 'env');
    const win = num(a, b, u, 'win'); M.facade.emissiveIntensity = win; wm.emissiveIntensity = win * 0.8; pinkRoof.emissiveIntensity = Math.max(0, win - 0.2) * 0.35; W.palaceGlow.material.opacity = 0.25 + Math.min(1, win) * 0.55; W.palaceBeam.material.opacity = 0.06 + Math.min(1, win) * 0.2;
    M.pink.emissiveIntensity = win * 0.4;
    const g = TOD[a].grade.map((v, i) => lerp(v, TOD[b].grade[i], u)); W.grade = g; W.exposure = num(a, b, u, 'exp'); W.bloom = num(a, b, u, 'bloom');
    const night = Math.min(1, win);
    W.pts[0].intensity = night * 14; W.pts[1].intensity = night * 10; W.pts.forEach((p) => (p.visible = night > 0.05));
    W.pts[0].position.set(focus.x - 3, focus.y + 2.4, focus.z + 2.5); W.pts[1].position.set(focus.x + 3.2, focus.y + 1.8, focus.z + 1.5);
    W.rotLights.forEach((l) => (l.visible = false));
    W.anim.forEach((f) => f(t));
    W.globe.rotation.y = t * 0.3; W.holo.position.y = 9 + Math.sin(t * 0.7) * 0.3;
    // petals & motes drift around the focus
    for (let i = 0; i < 420; i++) { const s = i * 12.9898; const ph = (i * 0.6180339) % 1; const fall = (t * (0.35 + 0.25 * ((i * 7) % 5) / 5) + ph * 10) % 10 / 10; const ang = s + t * 0.4 * (0.5 + ph);
      dm.position.set(focus.x + Math.cos(s * 3.1) * 14 + Math.sin(ang) * 1.2 + t * 0.3 % 14 - 7 * 0, focus.y + 9 * (1 - fall) - 0.4, focus.z + Math.sin(s * 1.7) * 14 + Math.cos(ang * 0.8) * 1.0); dm.rotation.set(t * 2 + i, t * 1.5 + s, t + ph * 6); dm.updateMatrix(); W.petals.setMatrixAt(i, dm.matrix); }
    W.petals.instanceMatrix.needsUpdate = true; dm.rotation.set(0, 0, 0);
    for (let i = 0; i < 260; i++) { const s = i * 7.31; motePos[i * 3] = focus.x + Math.sin(s) * 16 + Math.sin(t * 0.3 + s) * 1.5; motePos[i * 3 + 1] = focus.y + 0.4 + ((Math.sin(s * 2.3) * 0.5 + 0.5) * 9 + t * 0.35 * (0.4 + (i % 5) * 0.15)) % 9; motePos[i * 3 + 2] = focus.z + Math.cos(s * 1.3) * 16 + Math.cos(t * 0.25 + s) * 1.5; }
    W.motes.geometry.attributes.position.needsUpdate = true;
    W.puffs.forEach((p, i) => { p.material.color.copy(su.cloudCol.value).lerp(su.hor.value, 0.25); p.position.x += 0.0; });
    W.mist.forEach((p) => p.material.color.copy(su.hor.value).lerp(new THREE.Color('#ffffff'), 0.4));
  };
  W.groundY = (x, z) => { if (Math.abs(x - SX) < 8 && z < STZ && z > STZ - 12.6) return -0.17 * (Math.floor((STZ - z) / 0.9) + 1); if (z <= STZ - 12.6 && z > -152 && Math.abs(x - SX) < 26) return OY; return 0; };
  W.GZ = GZ; W.RX = RX; W.OZ = OZ; W.OY = OY;
  return W;
}
