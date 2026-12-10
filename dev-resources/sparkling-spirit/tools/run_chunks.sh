#!/bin/bash
# renders the film in 12 chunks (482 frames each) -> /tmp/work/chunks/cNN.mp4 ; title overlay on chunk 0
export PATH=/tmp/work/bin:$PATH
cd /tmp/ut-msp-game/dev-resources/sparkling-spirit/tools; mkdir -p /tmp/work/chunks
N=482
for i in $(seq ${1:-0} ${2:-11}); do
  F0=$((i*N)); F1=$(((i+1)*N)); out=/tmp/work/chunks/c$(printf %02d $i).mp4
  [ -f $out ] && continue
  ENC="-c:v libx264 -preset medium -crf 22 -maxrate 1900k -bufsize 3800k -pix_fmt yuv420p -g 48 -bf 2 -movflags +faststart"
  if [ $i -eq 0 ]; then
    python3 director.py stream $F0 $F1 2>>/tmp/work/chunks/err.txt | /tmp/work/build/render /tmp/work/build/world.bin 1280 720 1280 2>>/tmp/work/chunks/log.txt | \
      ffmpeg -nostdin -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -loop 1 -framerate 24 -t 9 -i /tmp/work/title.png \
      -filter_complex "[1:v]format=rgba,fade=t=in:st=0.6:d=1.6:alpha=1,fade=t=out:st=6.4:d=1.6:alpha=1[ti];[0:v][ti]overlay=0:0:eof_action=pass,format=yuv420p" $ENC $out.tmp.mp4
  else
    python3 director.py stream $F0 $F1 2>>/tmp/work/chunks/err.txt | /tmp/work/build/render /tmp/work/build/world.bin 1280 720 1280 2>>/tmp/work/chunks/log.txt | \
      ffmpeg -nostdin -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - $ENC $out.tmp.mp4
  fi
  echo "chunk $i rc=${PIPESTATUS[*]} $(date +%T)" >> /tmp/work/chunks/status.txt
  mv $out.tmp.mp4 $out
done
echo finished >> /tmp/work/chunks/status.txt
