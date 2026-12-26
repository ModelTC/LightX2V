#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
maca=${MACA_PATH:-/opt/maca}
compiler="$maca/mxgpu_llvm/bin/mxcc"
flags=(-x maca -std=c++17 -offload-arch=xcore1000 --maca-path="$maca" -O3 -fPIC -shared)
"$compiler" "${flags[@]}" -fmad=false geglu.cpp -o geglu.so
"$compiler" "${flags[@]}" -fmad=true resln.cpp -o resln.so
