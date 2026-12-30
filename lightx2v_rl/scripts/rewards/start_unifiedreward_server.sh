#!/usr/bin/env bash
# One Transformers judge per process. CUDA_VISIBLE_DEVICES selects its GPU.
set -euo pipefail
RL_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RL_MODULE_DIR="$(cd -- "$RL_SCRIPT_DIR/../.." && pwd)"
cd "$RL_MODULE_DIR/.."
RL_UR_PYTHON="${LIGHTX2V_UNIFIEDREWARD_PYTHON:-lightx2v_rl/.venv-unifiedreward/bin/python}"
RL_UR_MODEL="${LIGHTX2V_UNIFIEDREWARD_MODEL:-lightx2v_rl/models/rewards/unifiedreward}"
if [[ ! -x "$RL_UR_PYTHON" ]]; then
    printf 'UnifiedReward Python missing; run bash lightx2v_rl/scripts/setup/setup_unifiedreward_env.sh\n' >&2
    exit 1
fi
export PYTHONPATH="$RL_MODULE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-lightx2v_rl/models/.hf-runtime}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
exec "$RL_UR_PYTHON" -m lightx2v_rl.rewards.unifiedreward_server \
    --model "$RL_UR_MODEL" --served-model-name UnifiedReward \
    --host "${LIGHTX2V_UNIFIEDREWARD_HOST:-127.0.0.1}" \
    --port "${LIGHTX2V_UNIFIEDREWARD_PORT:-8792}" \
    --tensor-parallel-size "${LIGHTX2V_UNIFIEDREWARD_TP:-1}" \
    --gpu-memory-utilization "${LIGHTX2V_UNIFIEDREWARD_GPU_MEMORY:-0.85}" \
    --max-model-len "${LIGHTX2V_UNIFIEDREWARD_MAX_MODEL_LEN:-65536}" "$@"
