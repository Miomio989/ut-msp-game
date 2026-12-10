#!/bin/bash
# Twilight Soul: chunked render -> grade -> x264. usage: render_all.sh  (from /tmp/work/sm)
cd /tmp/work/sm; FF=/tmp/work/ffmpeg; mkdir -p chunks; : > chunks/list.txt; N=5784; C=12; per=$((N/C)); SS=${SS:-1.15}
GRADE="eq=contrast=1.04:saturation=1.0,colorbalance=rs=-0.02:bs=0.04:rm=0.0:bm=0.02:rh=0.04:bh=-0.03,unsharp=5:5:0.35:5:5:0.0"
ENC="-c:v libx264 -preset medium -crf 22 -maxrate 1800k -bufsize 3600k -pix_fmt yuv420p -x264-params keyint=48:min-keyint=48:scenecut=0 -r 24"
for i in $(seq $((C-1)) -1 0); do a=$((i*per)); b=$(((i+1)*per)); [ $i -eq $((C-1)) ] && b=$N
  [ -s chunks/c$i.mp4 ] && [ -z "$FORCE" ] && { continue; }
  if [ $i -eq 0 ]; then
    ./render /tmp/work/rout/world.bin /tmp/work/rout/tex.bin /tmp/work/rout/frames.bin /tmp/work/rout/idx.bin $a $b 1280 720 $SS 2> chunks/log$i.txt | $FF -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -framerate 24 -loop 1 -t 9 -i /tmp/work/title.png -filter_complex "[1:v]format=rgba,fade=in:st=1.0:d=1.4:alpha=1,fade=out:st=6.2:d=1.6:alpha=1[t];[0:v][t]overlay=0:0:enable='between(t,1.0,8)',$GRADE,format=yuv420p" $ENC chunks/c$i.mp4
  else
    ./render /tmp/work/rout/world.bin /tmp/work/rout/tex.bin /tmp/work/rout/frames.bin /tmp/work/rout/idx.bin $a $b 1280 720 $SS 2> chunks/log$i.txt | $FF -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -vf "$GRADE" $ENC chunks/c$i.mp4
  fi
  echo "chunk $i done $(date +%T)" >> chunks/progress.txt
done
for k in $(seq 0 $((C-1))); do echo "file 'c$k.mp4'" >> chunks/list.txt; done
$FF -y -loglevel error -f concat -safe 0 -i chunks/list.txt -i /tmp/work/in/track/nostalogic.mp4 -map 0:v -map 1:a -c:v copy -c:a copy -movflags +faststart -shortest /tmp/work/Twilight_Soul_Claude.mp4
echo ALLDONE >> chunks/progress.txt
