#!/bin/zsh
# One-time setup: Python packages, Intel Open Image Denoise, native programs.
# Needs: Apple Silicon Mac with hardware ray tracing, Xcode command line tools, uv, ffmpeg.
set -e
cd "${0:a:h}"
mkdir -p out data/sim
[[ -d .venv ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
if [[ ! -d vendor/oidn/lib ]]; then
  mkdir -p vendor/oidn
  curl -fL -o vendor/oidn.tgz "https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.arm64.macos.tar.gz"
  echo "98e0aca8e7ab69e9f4f0191582a500fd8b0d9085d68662f18ab6469e934a6efd  vendor/oidn.tgz" | shasum -a 256 -c -
  tar -xzf vendor/oidn.tgz -C vendor/oidn --strip-components=1
  rm vendor/oidn.tgz
fi
clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation src/skygen.mm -o out/skygen
./build.sh
