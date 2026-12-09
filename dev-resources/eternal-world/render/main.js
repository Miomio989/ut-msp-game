import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { FXAAShader } from 'three/addons/shaders/FXAAShader.js';
import { loadCharacter, texturesReady } from './char.js';
import { buildWorld } from './world.js';
import { createDirector, FPS, DURATION } from './dance.js';

const W = 1280, H = 720;
const Q = new URLSearchParams(location.search); const MS = +(Q.get('ms') ?? 0), SC = +(Q.get('sc') ?? 0.75), SH = +(Q.get('sh') ?? 1024), BL = +(Q.get('bl') ?? 1);
const RW = Math.round(W * SC), RH = Math.round(H * SC);
const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(1); renderer.setSize(RW, RH);
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, W / H, 0.1, 6000);
const rt = new THREE.WebGLRenderTarget(RW, RH, { type: THREE.HalfFloatType, samples: MS });
const composer = new EffectComposer(renderer, rt); composer.setSize(RW, RH); composer.setPixelRatio(1);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(RW / 2, RH / 2), 0.4, 0.6, 1.25); if (BL) composer.addPass(bloom);
composer.addPass(new OutputPass());
const fxaa = new ShaderPass(FXAAShader); fxaa.uniforms.resolution.value.set(1 / RW, 1 / RH); if (MS === 0) composer.addPass(fxaa);
const grade = new ShaderPass({
  uniforms: { tDiffuse: { value: null }, tint: { value: new THREE.Vector3(1, 1, 1) }, vig: { value: 0.32 }, fade: { value: 1 }, sat: { value: 1.16 }, time: { value: 0 } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',
  fragmentShader: `uniform sampler2D tDiffuse; uniform vec3 tint; uniform float vig,fade,sat,time; varying vec2 vUv;
  float h(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
  void main(){ vec2 d=vUv-0.5; float r2=dot(d,d); vec3 col; col.r=texture2D(tDiffuse,vUv+d*0.0016).r; col.g=texture2D(tDiffuse,vUv).g; col.b=texture2D(tDiffuse,vUv-d*0.0016).b;
    float l=dot(col,vec3(0.299,0.587,0.114)); col=mix(vec3(l),col,sat); col*=tint; col=mix(col,col*col*(3.0-2.0*col),0.28);
    col*=1.0-vig*r2*2.4; col+=(h(vUv*vec2(1280.,720.)+time)-0.5)*0.016; col*=fade; gl_FragColor=vec4(col,1.); }`,
});
composer.addPass(grade);
const out2d = document.createElement('canvas'); out2d.width = W; out2d.height = H; const ctx = out2d.getContext('2d');

let world, rig, dir, voc; const raycaster = new THREE.Raycaster(); const solids = [];
const R = (window.R = { ready: false });
const ss = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
(async () => {
  voc = await (await fetch('/assets/vocal.json')).json();
  world = await buildWorld(renderer, scene);
  rig = await loadCharacter(null); scene.add(rig.group);
  await texturesReady();
  scene.updateMatrixWorld(true);
  scene.traverse((o) => { if (!o.isMesh || o.isSkinnedMesh || o === world.sky) return; const mt = Array.isArray(o.material) ? o.material[0] : o.material; if (mt.transparent || mt.blending === THREE.AdditiveBlending || mt.type === 'MeshBasicMaterial' || mt.alphaTest > 0) return; if (o.isInstancedMesh && (o.count > 1500 || o.geometry.attributes.position.count < 80)) return; solids.push(o); });
  console.log('camera collision solids', solids.length);
  world.sun.shadow.mapSize.set(SH, SH);
  dir = createDirector(world.groundY, voc);
  console.log('max root speed m/beat', dir.maxSpeed.toFixed(2), 'shots', dir.shots.length);
  R.ready = true;
})();

function setup(f, ov = {}) {
  const st = dir.state(f);
  if (ov.cam) st.cam = Object.assign(st.cam, ov.cam);
  if (ov.ch) Object.assign(st.c, ov.ch);
  const D = st.D, focus = new THREE.Vector3(D.x, D.y + 1.0, D.z);
  if (!st.cam.shot.abs) { const o = new THREE.Vector3(D.x, D.y + 1.4, D.z), cp = new THREE.Vector3(...st.cam.pos), dv = cp.clone().sub(o), dist = dv.length(); dv.normalize(); raycaster.set(o, dv); raycaster.far = dist; const hh = raycaster.intersectObjects(solids, false); if (hh.length) { const d = Math.max(1.0, hh[0].distance - 0.4); cp.copy(o).addScaledVector(dv, d); st.cam.pos = [cp.x, cp.y, cp.z]; } }
  camera.fov = st.cam.fov; camera.position.set(...st.cam.pos); camera.up.set(0, 1, 0); camera.lookAt(...st.cam.look); camera.rotateZ(st.cam.roll || 0); camera.updateProjectionMatrix();
  rig.apply(st.c, st.feet, st.root);
  world.update(st.t, focus, camera.position);
  // rim light from behind the dancer (relative to camera)
  const back = new THREE.Vector3(D.x - camera.position.x, 0, D.z - camera.position.z).normalize();
  world.rim.position.set(D.x + back.x * 6 + back.z * 2, D.y + 5, D.z + back.z * 6 - back.x * 2); world.rim.target.position.set(D.x, D.y + 1.2, D.z);
  world.rim.color.copy(scene.fog.color).lerp(new THREE.Color('#ffffff'), 0.4); world.rim.intensity = 1.2 + 0.8 * Math.min(1, world.sun.intensity < 2 ? 1 : 0);
  renderer.toneMappingExposure = world.exposure * 1.0;
  bloom.strength = world.bloom; const g = world.grade; grade.uniforms.tint.value.set(g[0], g[1], g[2]);
  const fade = ss(st.t / 1.2) * (1 - ss((st.t - (DURATION - 3.5)) / 3.2)); grade.uniforms.fade.value = ov.nofade ? 1 : fade; grade.uniforms.time.value = (f % 97) * 0.37;
  return st;
}
function title(t) {
  const a = ss((t - 1.0) / 1.4) * (1 - ss((t - 6.4) / 1.6)); if (a <= 0.001) return;
  ctx.save(); ctx.globalAlpha = a; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  const cx = W / 2, cy = H * 0.42;
  ctx.font = '300 88px "Palatino Linotype","Book Antiqua","DejaVu Serif",Georgia,serif'; ctx.letterSpacing = '16px';
  const gr = ctx.createLinearGradient(0, cy - 50, 0, cy + 50); gr.addColorStop(0, '#ffffff'); gr.addColorStop(0.55, '#ffe9c4'); gr.addColorStop(1, '#ffb3d6');
  ctx.shadowColor = 'rgba(255,150,205,0.85)'; ctx.shadowBlur = 32; ctx.fillStyle = gr; ctx.fillText('ETERNAL WORLD', cx + 8, cy); ctx.shadowBlur = 8; ctx.fillText('ETERNAL WORLD', cx + 8, cy);
  ctx.shadowBlur = 0; ctx.letterSpacing = '0px'; const ly = cy + 72; const lg = ctx.createLinearGradient(cx - 330, 0, cx + 330, 0); lg.addColorStop(0, 'rgba(255,230,190,0)'); lg.addColorStop(0.5, 'rgba(255,235,200,0.95)'); lg.addColorStop(1, 'rgba(255,230,190,0)');
  ctx.fillStyle = lg; ctx.fillRect(cx - 330, ly, 660, 2);
  ctx.save(); ctx.translate(cx, ly + 1); ctx.rotate(Math.PI / 4); ctx.fillStyle = '#ffe9c4'; ctx.fillRect(-7, -7, 14, 14); ctx.restore();
  ctx.font = '400 24px "DejaVu Sans","Helvetica Neue",Arial,sans-serif'; ctx.letterSpacing = '9px'; ctx.fillStyle = 'rgba(255,245,235,0.92)'; ctx.shadowColor = 'rgba(255,150,205,0.6)'; ctx.shadowBlur = 10;
  ctx.fillText('MEIKO  ·  ULTIMATE IDOL: MEGA STAR PRO', cx + 4, ly + 44); ctx.restore();
}
function present(t, q) { ctx.imageSmoothingQuality = 'high'; ctx.drawImage(renderer.domElement, 0, 0, W, H); title(t); return out2d.toDataURL('image/jpeg', q); }
R.frame = async (f, q = 0.93) => { const st = setup(f); composer.render(); return present(st.t, q); };
R.warm = async (from) => { for (let f = Math.max(0, from - 36); f < from; f++) { const st = dir.state(f); rig.apply(st.c, st.feet, st.root); } };
R.shot = async (o) => {
  const f = o.f !== undefined ? o.f : Math.round((o.t || 0) * FPS);
  if (f > 0) await R.warm(f);
  const st = setup(f, { cam: o.cam, ch: o.ch, nofade: true }); composer.render(); return present(o.notitle ? 99 : st.t, 0.92);
};
