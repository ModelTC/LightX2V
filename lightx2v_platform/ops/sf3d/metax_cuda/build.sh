#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
maca=${MACA_PATH:-/opt/maca}
"$maca/mxgpu_llvm/bin/mxcc" -x maca -offload-arch=xcore1000 --maca-path="$maca" -O3 -fmad=false -fPIC -shared atlas.cpp -o atlas.so
