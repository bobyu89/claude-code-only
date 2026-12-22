#!/usr/bin/env bash
# Full build of the 10 s shot.   ./make.sh WORK ASSETS      (resumable: finished beauty frames are skipped)
set -euo pipefail
W=$(realpath -m "$1"); A=$(realpath -m "$2"); PY=${PYTHON:-python3}; cd "$(dirname "$0")"
mkdir -p "$W"/{ocean,fire,vol,depth,embers,beauty,final}
$PY fetch_assets.py "$A"
for n in ocean fire volume; do g++ -O3 -march=native -ffast-math -std=c++17 -pthread -o "$W/${n}_bin" cpp/$n.cpp; done
$PY layout.py "$W"; $PY post/dolphin.py "$W/dolphin.png"
[ -f "$W/ocean/0239_v.f32" ] || "$W/ocean_bin" "$W"
[ -f "$W/fire/heat.txt" ] || "$W/fire_bin" "$W"
[ -d "$W/node_modules/three" ] || npm install --prefix "$W" three@0.180
$PY blender/scene.py "$W" "$A" 0 240 1 --spp 12 --tag beauty
F=$(seq 0 239)
$PY post/compose.py "$W" depth beauty $F
"$W/volume_bin" "$W" 0 240 1 1
node threejs/capture.mjs "$W" 0 240 1
echo $F | tr ' ' '\n' | xargs -P "$(nproc)" -n 20 $PY post/compose.py "$W" final beauty "$W/final"
$PY post/score.py "$W/score.wav"
ffmpeg -y -framerate 24 -i "$W/final/%04d.png" -i "$W/score.wav" -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -vf scale=out_color_matrix=bt709:out_range=tv \
  -color_primaries bt709 -color_trc bt709 -colorspace bt709 -c:a aac -b:a 256k -af "volume=-1dB,afade=t=out:st=9.7:d=0.3" -shortest -movflags +faststart "$W/odyssey_troy_10s.mp4"
