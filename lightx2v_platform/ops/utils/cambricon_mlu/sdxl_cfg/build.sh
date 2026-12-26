#!/bin/bash
set -eu
cd "$(dirname "$0")"
docker run --rm --network=none --mount "type=bind,source=$PWD,target=/study" -w /study --entrypoint cncc lightx2v-mlu590-full-pbr:20261127 -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared cfg.mlu -o cfg.so -lcnrt
