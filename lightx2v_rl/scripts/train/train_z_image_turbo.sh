#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

NODE_RANK="${1:-}"
if [[ "$NODE_RANK" != 0 && "$NODE_RANK" != 1 ]]; then
    printf 'Usage: %s {0|1} [--algorithm longcat-geo] [--multi-reward [--pickscore-only] [--swanlab]] [--check-config|--print-config] [key=value ...]\n' "$0" >&2
    exit 2
fi
shift
RECIPE=z_image_turbo_diffusionart_flash
ALGORITHM_ARGS=()
if [[ "${1:-}" == --algorithm ]]; then
    if [[ "${2:-}" != longcat-geo || "${3:-}" != --multi-reward ]]; then
        printf '%s\n' 'Use --algorithm longcat-geo --multi-reward for Z-Image LongCat-Geo.' >&2
        exit 2
    fi
    RECIPE=z_image_turbo_longcat_geo
    ALGORITHM_ARGS=(--algorithm longcat-geo)
    shift 2
fi

if [[ "${1:-}" == --multi-reward ]]; then
    shift
    if [[ "${NNODES:-2}" != 2 || "${NPROC_PER_NODE:-8}" != 8 ]]; then
        printf '%s\n' 'The GenEval multi-reward launcher uses two nodes with eight GPUs each.' >&2
        exit 2
    fi
    if [[ "${1:-}" == --print-config ]]; then
        export PYTHONPATH="$PWD/lightx2v_rl${PYTHONPATH:+:$PYTHONPATH}"
        exec "${LIGHTX2V_RL_PYTHON:-$PWD/lightx2v_rl/.venv-rl/bin/python}" -m lightx2v_rl.train \
            --config "$RECIPE" --reward-config diffusionart_multireward "$@"
    fi
    exec bash "$SCRIPT_DIR/train_image_16gpu.sh" "$NODE_RANK" --z-image-turbo --multi-reward "${ALGORITHM_ARGS[@]}" "$@"
fi

NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TRAIN_PYTHON="${LIGHTX2V_RL_PYTHON:-$PWD/lightx2v_rl/.venv-rl/bin/python}"
export PYTHONPATH="$PWD/lightx2v_rl${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

args=(--config "$RECIPE" "$@")
if [[ "${1:-}" == --check-config || "${1:-}" == --print-config ]]; then
    exec "$TRAIN_PYTHON" -m lightx2v_rl.train "${args[@]}"
fi
if [[ "$NNODES" == 1 ]]; then
    exec "$TRAIN_PYTHON" -m torch.distributed.run --standalone --nproc-per-node="$NPROC_PER_NODE" \
        -m lightx2v_rl.train "${args[@]}"
fi
: "${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node address on both nodes.}"
exec "$TRAIN_PYTHON" -m torch.distributed.run --nnodes="$NNODES" --nproc-per-node="$NPROC_PER_NODE" \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29652}" \
    -m lightx2v_rl.train "${args[@]}"
