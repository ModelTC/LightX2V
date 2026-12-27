#!/usr/bin/env bash
cd "$(dirname "$0")/../../lightx2v_platform/ops/rope" || exit 1

case "$1" in
    mlu)
        cncc -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared \
            cambricon_mlu/hymotion.mlu -o cambricon_mlu/hymotion_rope.so -lcnrt || exit 1
        cncc -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared \
            ../hymotion_mlu/smoothing.mlu -o ../hymotion_mlu/libhymotion_smoothing.so -lcnrt
        ;;
    metax)
        maca="${MACA_PATH:-/opt/maca}"
        "$maca/mxgpu_llvm/bin/mxcc" -x maca -offload-arch=xcore1000 --maca-path="$maca" \
            -O3 -fmad=false -fPIC -shared metax_cuda/hymotion.cpp -o metax_cuda/hymotion_rope.so
        ;;
    *)
        echo "Usage: bash scripts/hymotion/build_rope.sh {mlu|metax}" >&2
        exit 2
        ;;
esac
