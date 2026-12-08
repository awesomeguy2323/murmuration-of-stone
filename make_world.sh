#!/bin/zsh
# Generates everything the renderer needs (a few minutes).
set -e
cd "${0:a:h}"
PY=.venv/bin/python
mkdir -p out data/sim
./out/skygen 8192 6 data/sky.raw 2.0 8.2 1.0   # atmosphere + volumetric clouds
$PY gen/terrain.py                             # eroded mountains, quarry
$PY gen/body.py                                # figures
$PY gen/cloth.py                               # cloaks, pennant
$PY gen/sail.py                                # sail
$PY gen/build.py build                         # assemble scene + camera move
$PY gen/fx.py rip                              # lake wave simulation
$PY gen/allframes.py                           # per-frame motion, particles, mist
$PY gen/audio.py                               # soundtrack
