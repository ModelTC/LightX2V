#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cncc -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared stencil.mlu -o trellis_stencil.so -lcnrt
