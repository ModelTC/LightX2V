#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../../lightx2v_platform/ops/ascend_npu"
bisheng -O2 --npu-arch=dav-2201 -fPIC -shared hymotion.asc -o hymotion_fused.so \
    -L"${ASCEND_HOME_PATH:?Source the CANN environment first}/lib64" -lascendcl -lruntime -lascendc_runtime
