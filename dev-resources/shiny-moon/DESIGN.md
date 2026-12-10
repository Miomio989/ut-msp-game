# "Shiny Moon" — MBSE CG music video (Claude session notes)

**Deliverable:** `outputs/Shiny Moon/Shiny_Moon_Claude.mp4` — 1280x720, 24 fps, 241 s (5784 frames), H.264 + AAC, track `nostalogic` (140 BPM). Title "Shiny Moon" opens the film.

## Critical review of what existed (and what was rebuilt)
| Found | Verdict | Action |
|---|---|---|
| `render.c` produced giant radial streaks on every floor and sloped surface (also visible in the old Ethereal Day previews) | **Renderer bug**, not a "style": near-plane clipped vertices could land at `z < NEAR` through float rounding, `make_sv` then dumped them to screen (0,0) with `iw=0` | `new_vert` now clamps clipped vertices to `NEAR*1.002` |
| Hard shadow acne stripes along the sun direction at low sun | fixed bias too small for grazing angles | slope-scaled depth bias + normal offset in `shadow_at` |
| Sun-only lighting, one sky texture, no indoor control | cannot make candle-lit interiors or a sunset progression | added point lights (14/frame), indoor ambient scale, two-sky blend, volumetric shafts through the shadow map, emissive-map slot, UV scroll (water), flame/streak sprites |
| Flat, diagram-like textures from the earlier suite | usable only as secondary detail | reused for stone/facade/carpet/curtain/door/gold; added dusk/golden/crimson 4096x2048 sky panoramas with moon, grass, water, wood, linen, slate, rock, leaded glass |
| Hand-posed "primitive" look | rejected | geometry built as real meshes: arched walls by slicing (true pointed-arch openings, jambs, soffits), lathe columns/fountain/bottles/glasses, tube-swept oak trunks + roots + limbs, bent alpha leaf cards with crown normals |

## Scenery (single continuous estate, ground height function `scene_a.ground`)
Oak grove + bench -> cobbled path -> arched viaduct over the river valley -> plaza (tiered fountain, rose gardens, lamp posts) -> grand stairs -> palace (facade with rose window, towers, flying buttresses, slate nave roof) -> foyer + dining nave (columns, ribbed vault, chandeliers, two long tables with place settings, candelabras) -> balcony (curtains, glass doors) ; rooftop terrace on the west wing with a rune circle. Distant citadels, aqueduct and mountains hide in height fog. Sun is low in the south behind the camera for most plaza shots; the moon hangs over the keep.

## Performance plan (beats from 140 BPM grid; vocal sections from demucs stem analysis)
0-8 title/establishing - 8-26 bench (rose) - 26-50 walk to the bridge - 50-68 chorus on the bridge (petals) - 68-93 cross the bridge - 93-137 plaza chorus (wand magic, then paper fan) - 137-163 walk to the doors - 163-170 doors open by magic (sun shafts) - 170-184 enter - 184-200 foyer dance, chandeliers ignite - 200-216 dining hall: bottle/glass pour + toast, table candles - 216-223 curtains and balcony doors open - 223-241 terrace finale with the rune circle at sunset. Cuts happen only where the character visibly changes place (93, 200, 216, 223 s).

## Pipeline
`parse_xps.py` -> `build_world.py` (scene2/scene_a/scene_b + `char.py`) -> `shiny.py` (path, IK, dynamics, lip-sync, props, VFX, camera, light/sky grading -> frames.bin) -> `render.c` (OpenMP tiled visibility-buffer rasteriser) -> ffmpeg (title overlay, x264, audio). Audio analysis: `audio_an.py` (demucs vocals, pyin pitch, LPC formants).
