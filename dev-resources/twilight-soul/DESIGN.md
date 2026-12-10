# "Twilight Soul" - MBSE CG music video (Claude session notes)

**Deliverable:** `outputs/Twilight Soul/Twilight_Soul_Claude.mp4` - 1280x720, 24 fps, 241 s (5784 frames), H.264 + original AAC track (`nostalogic`, 140 BPM, vocal). Title card "TWILIGHT SOUL" opens the film.

## Critical audit of the inherited Shiny Moon pipeline (what was judged poor and replaced)
| Found | Verdict | Action |
|---|---|---|
| Stone: 6 px-mortar brick grid, one tone, glossy lilac sheen, white facade | cheap, cartoonish | `tex3.stone_wall` - dressed ashlar with per-block tone/tilt, bevelled chipped joints, rain streaks, soot, lichen, tangent-space normals; materials darkened/de-glossed |
| Towers = cylinder + orange window grid + white specular stripe; 70 identical "pencils" crowding the sky | amateur silhouette | `towers.py` - 3 profile families (flared plinth + corbelled gallery, stepped keep, tapering), pinnacled turrets, gilded spire ribs, dormers; recessed lancet windows with moulded frames baked in `palace_facade_*` (lit/unlit mix); far districts reduced and diversified with buttressed cathedral halls |
| Harlequin diamond "stained glass" rose window and tiled leaded windows | wrong, no craft | `tex3.rose_window` (12 petals, 24-cell ring, trefoil ring, stone tracery, hand-blown glass variation) and `tex3.lancet_glass` (quarry diamonds, cobalt border, ruby/cobalt medallions, tracery oculus) |
| Oak trunks = 10-ring frusta (stacked "pagoda" silhouette), sparse dark foliage | broken | 32-ring trunk with root flare, two-sided bark, 2.3x denser backlit leaf cards with warm SSS |
| Blurry flat grass | low quality | 190k hand-placed tileable blade strokes + wildflowers |
| Hard overcast fog, cold ambient | flat mood | stronger height fog (aerial perspective into the sky horizon colour), warmer/darker ambient, contrast 1.08, post grade in ffmpeg (split-tone, light unsharp) |

## Pipeline
`parse_xps.py` (Meiko XPS ascii -> pickle) -> `textures_gen_dark_serenity_base.py` + `tex2.py` (skies, base suite) -> `tex3.py` (v3 overrides) -> `build_world.py` (`scene2` materials, `scene_a` exterior, `scene_b` interior, `towers`, `char`) -> `audio_an.py` (demucs vocal stem, pyin, LPC formants, beat grid) -> `shiny.py` (214-bone IK choreography, spring hair/skirt dynamics, formant lip-sync, prop interactions, wand/petal/fountain VFX, 45-shot camera director, light/sky progression) -> `render.c` (OpenMP tiled visibility-buffer PBR rasteriser, 1.15x supersampled) -> `render_all.sh` (12 chunks, grade, x264, title overlay via `title.py`, audio mux).

## Route (single continuous estate)
Oak grove + bench (rose) -> cobbled path -> arched viaduct over the river -> plaza (tiered fountain, rose gardens, lamps) -> grand stairs -> palace doors (opened by wand magic) -> foyer + candle-lit dining nave (wine pour/toast) -> curtained balcony -> west terrace rune circle at sunset. Sky blends dusk -> gold -> crimson; sun drops from 24 deg to under 2 deg.
