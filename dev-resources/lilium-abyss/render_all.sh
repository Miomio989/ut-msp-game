#!/bin/bash
cd /tmp/work/out
FF=/usr/bin/ffmpeg
N=5784; C=10; per=$((N/C))
GRADE="eq=contrast=1.05:saturation=1.06:brightness=0.005,colorbalance=rs=-0.015:bs=0.020:rm=0.010:bm=0.015:rh=0.020:bh=-0.020,unsharp=5:5:0.30:5:5:0.0"
ENC="-c:v libx264 -preset medium -crf 20 -maxrate 2600k -bufsize 5200k -pix_fmt yuv420p -x264-params keyint=48:min-keyint=48:scenecut=0 -r 24"
mkdir -p chunks; : > chunks/list.txt; : > chunks/progress.txt
for i in $(seq 0 $((C-1))); do
  a=$((i*per)); b=$(((i+1)*per)); [ $i -eq $((C-1)) ] && b=$N
  [ -s chunks/c$i.mp4 ] && [ -z "$FORCE" ] && continue
  if [ $i -eq 0 ]; then
    ./render world.bin tex.bin frames.bin idx.bin $a $b 1280 720 1.0 2> chunks/log$i.txt | $FF -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -framerate 24 -loop 1 -t 8 -i /home/z/my-project/work/title.png -filter_complex "[1:v]format=rgba,fade=in:st=1.2:d=1.4:alpha=1,fade=out:st=6.4:d=1.6:alpha=1[t];[0:v][t]overlay=0:0:enable='between(t,1.2,8.0)',$GRADE,format=yuv420p" $ENC chunks/c$i.mp4
  else
    ./render world.bin tex.bin frames.bin idx.bin $a $b 1280 720 1.0 2> chunks/log$i.txt | $FF -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -vf "$GRADE,format=yuv420p" $ENC chunks/c$i.mp4
  fi
  echo "chunk $i done $(date +%T)" >> chunks/progress.txt
done
for k in $(seq 0 $((C-1))); do echo "file 'c$k.mp4'" >> chunks/list.txt; done
$FF -y -loglevel error -f concat -safe 0 -i chunks/list.txt -i /tmp/track/nostalogic.mp4 -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -movflags +faststart -shortest "/home/z/my-project/ut-msp-game/outputs/Lilium Abyss/Lilium_Abyss_GLM-4.6.mp4"
echo ALLDONE >> chunks/progress.txt
