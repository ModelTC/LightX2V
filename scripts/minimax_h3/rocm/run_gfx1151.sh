#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: bash $0 MODEL_ROOT CONFIG_JSON {cache-fl2av|cache-ref2av|i2av|l2av|fl2av|ref2av} [inference flags...]" >&2
    exit 2
fi

model=$1
config=$2
task=$3
shift 3
case "$task" in
    i2av|l2av|fl2av|cache-fl2av) variant=fl2av ;;
    ref2av|cache-ref2av) variant=ref2av ;;
    *) echo "Unsupported task $task" >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PLATFORM=amd_rocm DTYPE=BF16 SENSITIVE_LAYER_DTYPE=BF16 LORA_DTYPE=BF16
common=(--model_cls minimax_h3 --model-variant "$variant" --model_path "$model" --config_json "$config")
if [[ $task == cache-* ]]; then
    exec python "$root/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py" "${common[@]}" "$@"
fi
exec python -u -m lightx2v.infer "${common[@]}" --task "$task" "$@"
