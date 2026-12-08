#!/bin/zsh
# Final render: 600 frames, 2560x1440, 60 fps. About 2 hours on an M4; needs ~7 GB free.
set -e
cd "${0:a:h}"
mkdir -p out/final out/arc
.venv/bin/python gen/archive.py out/final out/arc 600 &
ARCHIVER=$!
trap 'kill $ARCHIVER 2>/dev/null || true' EXIT
# config/spp.txt = samples planned per frame, config/ms.txt = benchmarked cost per sample (M4).
# --deadline lowers the sample count as needed to aim for this many seconds.
caffeinate -is ./out/render --quiet --frames 0:600:1 --w 2560 --h 1440 --slices 5 \
  --sppfile config/spp.txt --msfile config/ms.txt --deadline 6900 --out out/final
wait $ARCHIVER
.venv/bin/python gen/finish.py murmuration.mp4
