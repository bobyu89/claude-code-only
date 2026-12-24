#!/usr/bin/env bash
# Simulates everything that needs a compiler, a browser or SciPy, and packs it with the scripts into a folder that run.py can finish
# on any computer with the official Blender.      ./make.sh BLENDER WORK ASSETS KIT
set -euo pipefail
B=$(realpath "$1"); W=$(realpath -m "$2"); A=$(realpath -m "$3"); K=$(realpath -m "$4"); PY=${PYTHON:-python3}; cd "$(dirname "$0")"
bl() { "$B" --background --factory-startup --python-exit-code 1 --python "$@"; }
mkdir -p "$W"/{ocean,fire,vol,depth,embers} "$K"/{blender,post,work/fire}
for n in fire volume; do g++ -O3 -march=native -ffast-math -std=c++17 -pthread -o "$W/${n}_bin" cpp/$n.cpp; done
bl fetch_assets.py -- "$A"; bl layout.py -- "$W"; $PY post/dolphin.py "$W/dolphin.png"
[ -f "$W/fire/heat.txt" ] || "$W/fire_bin" "$W"
[ -d "$W/node_modules/three" ] || npm install --prefix "$W" three@0.180
bl ocean.py -- "$W"
bl blender/scene.py -- "$W" "$A" 0 240 1 --spp 1 --tag z                 # depth only
bl post/compose.py -- "$W" depth z $(seq 0 239)
"$W/volume_bin" "$W" 0 240 1 1
node threejs/capture.mjs "$W" 0 240 1
$PY post/score.py "$W/score_raw.wav"
ffmpeg -v error -y -i "$W/score_raw.wav" -af "volume=-1dB,afade=t=out:st=9.7:d=0.3" -ar 48000 -c:a pcm_s16le "$K/work/score.wav"
bl post/pack.py -- "$W" "$K/work"
cp "$W/dolphin.png" "$K/work/"; cp "$W/fire/heat.txt" "$K/work/fire/"
cp run.py layout.py ocean.py fetch_assets.py KIT_README.md "$K/"; cp blender/{geo,scene}.py "$K/blender/"; cp post/{compose,encode}.py "$K/post/"
