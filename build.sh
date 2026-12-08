#!/bin/zsh
cd "${0:a:h}" && clang++ -std=c++17 -O3 -fobjc-arc -Wno-vla -Wno-deprecated -Ivendor/oidn/include -Lvendor/oidn/lib -lOpenImageDenoise -Wl,-rpath,@executable_path/../vendor/oidn/lib -framework Metal -framework Foundation -framework Accelerate src/main.mm -o out/render
