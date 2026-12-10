# "Vibrant Mood" - production design notes (MBSE CG department)
Deliverable: ~4 min 720p CG music video; Meiko sings track0 ("nostalogic") through a dark-fantasy palace estate at golden hour -> sunset.

## Studio review of earlier attempts (critical)
- ethereal-day: pale, flat white streak geometry, no mood, toy-like stage -> rejected as a base; nothing reusable besides the XPS parsing idea.
- MBSE references: ornate dark red/gold, hard rim light, glow, dense detail, painterly high contrast -> this is the finish we target (crimson + gold + deep blue shadows, bloom, rim).

## Juxtapositions (generic vs. professional) and decisions
| cheap / generic | decision |
|---|---|
| boxes + one flat texture | kit-built gothic architecture (pointed arches, buttresses, spires, cornices), metric-UV PBR-ish textures with normal/spec maps, vertex AO |
| single background | one continuous route: oaks+river -> bridge -> fountain court -> rose garden -> great hall -> dining room -> window/balcony -> roof; she walks it (planted-foot IK), no teleporting |
| sine-wave mouth | vocal stem envelope + formants (F1/F2) -> jaw/lip/corner bones, blinks, brow acting |
| static sky | procedural 3-layer clouds, sun elevation animated to sunset, fog + god rays + bloom, stars at dusk |
| stiff walking | footstep planner, 2-bone IK legs/arms, pelvis weight shift, spring-damped hair & skirt |
| props glued | hand IK + grip poses, props as skinned/rigid dynamic objects; door/curtain/fan driven by animation |
| one lens | per-shot lens/DoF/focus, dolly/crane/orbit/handheld sway, beat-cut editing |

## Pipeline
python (numpy) world/rig/choreo -> binary frame stream -> custom C renderer (visibility buffer, cascaded shadow maps, deferred shading, DOF/bloom/god-rays/FXAA) -> ffmpeg (x264 + AAC).
