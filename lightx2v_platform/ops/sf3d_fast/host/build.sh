#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
origin=${SF3D_NATIVE:?Set SF3D_NATIVE to the Stable Fast 3D checkout}
tex="$origin/texture_baker/texture_baker/csrc"
build=$(mktemp -d)
trap 'rm -f "$build/bvh_build.inc"; rmdir "$build"' EXIT
# A zero-only UV axis can leave the upstream AABB upper bound at FLT_MIN.
# Skip that unsplittable axis before 0 * infinity can become a NaN bin index.
sed -e '/float scale = BINS \/ (boundsMax - boundsMin);/a\
    if (!std::isfinite(scale)) continue;' -e '/^#include <ATen/d' -e '/^#include <torch/d' -e '/^torch::Tensor rasterize_cpu/,$d' "$tex/baker.cpp" > "$build/bvh_build.inc"
grep -qF 'if (!std::isfinite(scale)) continue;' "$build/bvh_build.inc"
g++ -std=c++17 -include cmath -O3 -march=native -shared -fPIC -fopenmp -fvisibility-inlines-hidden -I"$build" -I"$tex" raster.cpp -o sf_geometry.so
