#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
model="${1:-}"
preset="configs/train/flow/mlu590/$model.yaml"
if [[ $# != 1 || "$model" == */* || ! -f "$preset" ]]; then
    echo "Usage: bash $0 {qwen-image-2512|longcat-image|z-image}" >&2
    exit 2
fi
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
export LD_LIBRARY_PATH="${NEUWARE_HOME}/lib64:${NEUWARE_HOME}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PLATFORM=cambricon_mlu
export PYTORCH_MLU_ALLOC_CONF="${PYTORCH_MLU_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ "$model" == z-image ]]; then
    export PYTHONPATH="${LIGHTX2V_PLUGIN_ROOT:-/data/wushuo_metax/lightx2v_train_plugin}${PYTHONPATH:+:$PYTHONPATH}"
fi

exec torchrun --standalone --nproc-per-node=8 train.py --config "$preset"
