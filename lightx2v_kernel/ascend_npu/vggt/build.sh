#!/bin/bash
set -e
cd "$(dirname "$0")"
source "${CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}" >/dev/null
bisheng -O2 -fPIC -shared --npu-arch=dav-2201 -std=c++17 resize.asc -o resize.so -L"$ASCEND_HOME_PATH/lib64" -lascendc_runtime -lruntime -lascendcl
