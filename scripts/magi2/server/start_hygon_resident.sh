#!/usr/bin/env bash
set -eo pipefail
lightx2v_path=$(cd "$(dirname "$0")/../../.." && pwd)
model_path=${MODEL_PATH:?Set MODEL_PATH to the local MAGI-2 checkpoint directory}
export PLATFORM=hygon_dcu DTYPE=BF16
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MAGI2_FUSED_ACT=${MAGI2_FUSED_ACT:-1}
export MAGI2_FUSED_COMBINE=${MAGI2_FUSED_COMBINE:-1}
source "$lightx2v_path/scripts/base/base.sh"
export PROFILING_DEBUG_LEVEL=0
export PYTORCH_ALLOC_CONF=expandable_segments:False
export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_ALLOC_CONF"

case "${NNODES:-1}" in
    1) launch=(--standalone); cards=8 ;;
    2)
        : "${MASTER_ADDR:?Set MASTER_ADDR to the address of rank 0}"
        : "${NODE_RANK:?Set NODE_RANK to 0 or 1}"
        launch=(--nnodes=2 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}")
        cards=16 ;;
    *) echo "Use one or two 8-card nodes" >&2; exit 2 ;;
esac
exec torchrun "${launch[@]}" --nproc-per-node=8 "$lightx2v_path/scripts/magi2/server/hygon_resident.py" \
    --model-path "$model_path" --config "$lightx2v_path/configs/magi2/platforms/hygon_bw1000/magi2_bw1000_${cards}gpu_resident.json" \
    --output "${OUTPUT_DIR:-$lightx2v_path/save_results/bw1000_${cards}}" "$@"
