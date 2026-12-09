#!/bin/bash
# fills any missing frame with the previous one, then encodes 720p H.264 + original AAC audio
cd /tmp/work/frames || exit 1
python3 - <<'PY'
import os
N=5784; last=None; miss=0
for i in range(N):
    f='%05d.jpg'%i
    if os.path.exists(f): last=f
    else:
        miss+=1
        if last: os.system(f'cp {last} {f}')
print('missing filled:',miss)
PY
OUT="/tmp/ut-msp-game/outputs/Eternal World"; mkdir -p "$OUT"
/tmp/work/ffmpeg -y -loglevel error -framerate 24 -i %05d.jpg -i /tmp/work/track0/nostalogic.mp4 -map 0:v -map 1:a -t 241 \
  -vf "scale=1280:720:flags=lanczos,format=yuv420p" -c:v libx264 -preset slow -crf 23 -maxrate 3500k -bufsize 7000k -pix_fmt yuv420p -movflags +faststart \
  -c:a aac -b:a 128k -shortest "$OUT/Eternal World - Claude (Anthropic).mp4"
ls -la "$OUT"
