# "Sparkling Spirit" - production design notes (MBSE CG department)

Deliverable: ~4:01, 720p CG music video. Meiko sings track0 through a dark-fantasy palace estate, golden hour -> sunset.
Base: the Vibrant Mood pipeline (python/numpy director -> binary frame stream -> custom OpenMP C renderer -> ffmpeg), re-graded and re-directed.

## Studio review of the inherited Vibrant Mood build (critical)
- Palette reads pastel / theme-park (white marble, lilac sky) -> not Demon's Souls / Castlevania. Needs soot-dark stone, bruised sunset, heavy clouds, ground mist.
- Great hall and dining room crush to black; several camera positions face blank brick walls; two preview moments are almost empty frames.
- Lip-sync was driven by a rough vocal envelope -> rebuild from a separated vocal stem.
- Title card, credits text and naming must be "Sparkling Spirit".

## Decisions made this session (what changed vs. the inherited build, and why)
| problem found in audit | decision |
|---|---|
| pastel / theme-park sky and marble | look.py re-grade: sooty zenith, hot horizon, storm-bellied clouds (cover 0.90), 2x denser low mist, warm-violet bounce instead of neon-blue shadows, contrast 1.22, vignette, god-rays 0.5; marble tinted down |
| black / unlit interiors, black frame behind closed balcony doors | interior exposure 1.42 and interior lighting window extended to 163 s; camera BOUNDS split so the camera never sits behind a closed door |
| camera facing blank brick walls (t=96, 125, 143) | re-blocked those shots (rear-follow up the stairs, front-right through the lit doorway, fan dance looking down the nave) |
| rough lip-sync from the full mix | htdemucs vocal stem (memory-bounded 24 s windows, sep.py) -> energy + F1/F2 formants (vocal_analysis.py) -> jaw/wide/round visemes, jaw gain 1.3 for readability |
| orange speckle on the nose bridge (iris-overlay layer z-fights with the skin) | overlay mesh removed; amber iris colour baked into the eye texture by hue-shift; close key light reduced; skin SSS 0.9 -> 0.65 |
| title | "Sparkling Spirit" gold title card with sparkles, fades in at 0.6 s |
Pipeline: python director -> binary frame stream -> OpenMP C renderer (1280x720) -> x264, rendered in 12 chunks of 482 frames, concatenated and muxed with the original track.
