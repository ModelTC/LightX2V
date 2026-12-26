#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${CNCC:-cncc}" -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared texture.mlu -o texture.so -lcnrt
