# "Lilium Abyss" — MBSE CG music video (GLM session notes)

**Deliverable:** `outputs/Lilium Abyss/Lilium_Abyss_GLM-4.6.mp4` — 1280×720, 24 fps, 241 s (5784 frames),
H.264 + AAC, track `nostalogic` (140 BPM, vocal). Title "LILIUM ABYSS" opens the film.

## Critical audit of the inherited pipeline (what was judged poor and rebuilt)
| Found | Verdict | Action |
|---|---|---|
| Flat, overexposed ivory palace with no occlusion; everything floats | renderer lacked AO | added screen-space SSAO (12-sample hemisphere, normal buffer) + world-space detail-texture shading |
| Giant radial sprite glows that washed the frame into rainbow bands | sprite pass corrupted the HDR buffer | disabled the legacy sprite pass; flames/magic rebuilt as emissive geometry (cones, rune ring), which is stable and reads better with bloom |
| Toy-like flat sky with a hard horizon band | wrong sky model | new 4096×2048 equirect skies (dusk / gold / crimson) with domain-warped cumulus, sun-side silver lining, soft horizon haze, stars |
| Bench scene buried behind a tall dark backrest, character kneeling on the ground | bad prop design | backless stone bench, re-scaled seat, sit IK retuned |
| Roof terrace buried inside the nave roof | geometry placement error | terrace moved to the west front (x 124–140, y 48), overlooking the bridge and the sunset |
| Green golf-course lawn | albedo too saturated | desaturated teal-olive grass, detail noise, SSAO grounding |

## Scenery (single continuous estate)
Cliff garden (lily pond, stone bench, oaks, cypresses, angel statues, gravel walks) → gothic bridge over the
abyss (four pointed arches, piers, parapet statues, lamps, river 50 m below) → forecourt → grand stairs →
ivory palace (rose window, three portals, twin spires, flying buttresses, slate nave roof) → candle-lit nave
(ribbed vault, columns, chandeliers, long table with plates/goblets/candelabra, banners, curtains) → roof
terrace with rune circle at sunset. Distant citadel spires and mountains in the haze; the sun sets from 16°
to 1.4° across the film.

## Performance plan (140 BPM grid; vocal envelope from the project's vocal.json)
0–8 title/establishing – 8–18 walk into the garden – 18–36 bench, rose, singing – 36–48 garden chorus (wand)
– 48–64 walk to the bridge (fan) – 64–104 bridge choreography (wand) – 104–124 cross to the palace –
124–140 stairs, doors opened by magic – 140–150 enter the nave – 150–164 wine pour/toast/drink at the long
table – 164–172 curtain moment – 172–196 roof-terrace chorus – 196–220 sunset finale – 220–241 outro.
Cut only at the roof transition (172 s); all other moves are continuous walks.

## Pipeline
`parse_xps.py` → `meiko.pkl` (214-bone rig) · `tex_lilium.py` + `texbase.py` (skies, PBR suite, sprites) ·
`scene_lilium.py` (estate, props, emissive flames) · `perform.py` (IK choreography, lip-sync from vocal
formants, hair/skirt springs, props, camera director, frame writer) · `render.c` (OpenMP tiled
visibility-buffer rasteriser, SSAO, sun shadows, sky, fog, DOF, bloom, filmic grade) · `render_all.sh`
(10 chunks, grade, x264, title overlay, AAC mux).

## Known limitations
The software rasteriser has no global illumination; interiors rely on point lights + ambient scaling.
The character is the stock XPS Meiko model (anime proportions); facial performance is bone-based
(jaw, lips, lids, brows) driven by the vocal envelope, not blend-shape capture.
