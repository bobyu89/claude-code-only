#!/usr/bin/env bash
# Prepares everything a segment needs that takes a compiler or a browser: depth pass, volumes, sparks. Resumable. Then run.py finishes it.
#   film/make.sh SEGMENT BLENDER [WORK] [ASSETS]        FIRE=dir shared fire simulation (2.6 GB)   DRAFT=1 half size, for a preview work folder
set -euo pipefail
N=$1; B=$(realpath "$2"); cd "$(dirname "$0")"; case $N in [0-9]) S=seg$N;; *) S=$N;; esac
W=$(realpath -m "${3:-work/$S}"); A=$(realpath -m "${4:-../assets}"); F=$(realpath -m "${FIRE:-$W/../fire}"); PY=${PYTHON:-python3}
bl() { "$B" --background --factory-startup --python-exit-code 1 --python "$@"; }
T=$(realpath -m "$W/../tools"); mkdir -p "$W" "$F" "$T"
[ "$T/volume" -nt volume.cpp ] || g++ -O3 -march=native -ffast-math -std=c++17 -pthread -o "$T/volume" volume.cpp
if [ ! -f "$F/heat.txt" ] || [ ! -f "$F/0335.vol" ]; then g++ -O3 -march=native -ffast-math -std=c++17 -pthread -o "$T/fire_sim" ../cpp/fire.cpp; mkdir -p "$F.sim"; ln -sfn "$F" "$F.sim/fire"; "$T/fire_sim" "$F.sim"; fi
NM=${NODE_MODULES:-$T/node_modules}; [ -d "$NM/three" ] || npm install --prefix "$T" three@0.180
bl ../fetch_assets.py -- "$A" $("$B" --background --factory-startup --python-exit-code 1 --python seg.py -- "$N" | grep aerial_); cp "$F/heat.txt" "$W/"; [ -f "$W/dolphin.png" ] || $PY ../post/dolphin.py "$W/dolphin.png"
bl render.py -- "$N" "$W" "$A" --spp 1 --tag z --skip beauty --scale "$([ "${DRAFT:-}" ] && echo 50 || echo 100)"
bl pack.py -- "$N" "$W" --fire "$F" --volume "$T/volume" --node "$NM"
