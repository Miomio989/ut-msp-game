# "Eternal World" — production design notes (MBSE CG department)

Role: senior CG artist. Deliverable: ~4 min 720p music-video cinematic, Meiko (Blue Crystal) singing **nostalogic** (track0).

## Findings from studying the project
- References (past-projects.zip): Chinese MMO/browser-game key art & UI — dark ornate gold/red, dense detail, strong rim light,
  glowing FX, volumetric glow. The *finish* we must match: vivid, painterly, high-contrast, saturated accents, bloom, atmosphere.
- Model: XPS, 214 bones (full face rig: jaw, lips, mouth corners, lids, brows, eyeballs, teeth), 104 parts (49 hidden
  expression overlays are skipped, 55 visible), 96 PNG maps (diffuse / lightmap(AO) / normal / specular).
  Bones have NO rest rotation (world-axis aligned), so FK in parent space is predictable. T-pose rest.
- Track: 4:01, ~140 BPM (beat grid fitted by onset autocorrelation + comb search), quiet outro after 3:56.

## Planning juxtapositions (critical review)
| Cheap / generic | What we do instead |
|---|---|
| flat cartoon outline, clip-art city of boxes | lathe/extruded architecture with bevel profiles, window/panel canvas textures, emissive lines, haze layers, bloom |
| character slides over floor | two-bone leg IK with planted feet, pelvis follows, footstep planner, pivots on the ball of the foot |
| mouth flaps on a sine wave | vocals separated from the mix (demucs), per-frame loudness + vowel spectral centroid -> jaw/lip/corner bones |
| single static backdrop | 5 locations along one continuous walkable route, day -> golden hour -> twilight -> night arc |
| random wobbling | beat-locked 8-count phrase library, mirrored variations, spring-damped hair/skirt secondary motion |
| one lens, one angle | shot list (wide establishing, dolly, crane, orbit, low hero, close-up), focal length per shot, DOF |

## Art direction
Mirror's Edge: clean white architecture, hard primary-colour accents, crisp rooftops, huge sky. Dragon Ball / PSO: capsule domes,
rounded pods, teal/magenta energy conduits, floating rings & emblems. Distant pink Disney-like palace with FFXIII/FFXIV
ornamentation: pink roofs, white-gold walls, central crystal keep, long bridges, mist.

## Pipeline
`tools/` = converters & analysis; `render/` = three.js scene + deterministic frame renderer (headless Chrome / SwiftShader) piped to ffmpeg.
