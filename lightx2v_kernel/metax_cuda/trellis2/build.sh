#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
maca=${MACA_PATH:-/opt/maca}
"$maca/mxgpu_llvm/bin/mxcc" -x maca -offload-arch=xcore1000 --maca-path="$maca" -O3 -fmad=false -fPIC -shared qkv.cpp -o trellis_heads.so
nm -D --defined-only trellis_heads.so | grep ' T trellis_heads$'
