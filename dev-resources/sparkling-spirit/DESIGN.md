# "Sparkling Spirit" - production design notes (MBSE CG department)

Deliverable: ~4:01, 720p CG music video. Meiko sings track0 through a dark-fantasy palace estate, golden hour -> sunset.
Base: the Vibrant Mood pipeline (python/numpy director -> binary frame stream -> custom OpenMP C renderer -> ffmpeg), re-graded and re-directed.

## Studio review of the inherited Vibrant Mood build (critical)
- Palette reads pastel / theme-park (white marble, lilac sky) -> not Demon's Souls / Castlevania. Needs soot-dark stone, bruised sunset, heavy clouds, ground mist.
- Great hall and dining room crush to black; several camera positions face blank brick walls; two preview moments are almost empty frames.
- Lip-sync was driven by a rough vocal envelope -> rebuild from a separated vocal stem.
- Title card, credits text and naming must be "Sparkling Spirit".
