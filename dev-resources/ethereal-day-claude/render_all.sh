#!/bin/bash
cd /tmp/work; FF=$(python3 -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"); mkdir -p chunks; rm -f chunks/*.mp4; : > chunks/list.txt
SS=1.15; N=5784; C=4; per=$((N/C))
for i in $(seq 0 $((C-1))); do a=$((i*per)); b=$(((i+1)*per)); [ $i -eq $((C-1)) ] && b=$N
  ENC="-c:v libx264 -preset medium -crf 23 -maxrate 1700k -bufsize 3400k -pix_fmt yuv420p -g 48 -movflags +faststart"
  if [ $i -eq 0 ]; then
    ./render out/world.bin out/tex.bin out/frames.bin out/idx.bin $a $b 1280 720 $SS 2> chunks/log$i.txt | $FF -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -framerate 24 -loop 1 -t 9 -i title.png -filter_complex "[1:v]format=rgba,fade=in:st=1.2:d=1.2:alpha=1,fade=out:st=6.4:d=1.4:alpha=1[t];[0:v][t]overlay=0:0:enable='between(t,1.2,8)',format=yuv420p" $ENC chunks/c$i.mp4
  else
    ./render out/world.bin out/tex.bin out/frames.bin out/idx.bin $a $b 1280 720 $SS 2> chunks/log$i.txt | $FF -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - $ENC chunks/c$i.mp4
  fi
  echo "file 'c$i.mp4'" >> chunks/list.txt; echo "chunk $i done $(date +%T)" >> chunks/progress.txt
done
echo ALLDONE >> chunks/progress.txt
