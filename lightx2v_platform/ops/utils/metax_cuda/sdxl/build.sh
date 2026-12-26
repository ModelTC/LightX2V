#!/bin/bash
set -eu
cd "$(dirname "$0")"
/opt/maca/mxgpu_llvm/bin/mxcc -x maca -offload-arch=xcore1000 --maca-path=/opt/maca -O3 -fmad=false -fPIC -shared geglu.cpp -o geglu.so
/opt/maca/mxgpu_llvm/bin/mxcc -x maca -std=c++17 -offload-arch=xcore1000 --maca-path=/opt/maca -O3 -fmad=true -fPIC -shared resln.cpp -o resln.so
