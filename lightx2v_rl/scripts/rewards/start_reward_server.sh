#!/usr/bin/env bash
# Start an isolated HPS, VideoAlign or PickScore reward service.
set -euo pipefail

RL_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RL_MODULE_DIR="$(cd -- "$RL_SCRIPT_DIR/../.." && pwd)"
cd "$RL_MODULE_DIR/.."
export PYTHONPATH="$RL_MODULE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$RL_MODULE_DIR/models/.hf-runtime}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
RL_REWARD_PYTHON="${LIGHTX2V_REWARD_PYTHON:-$RL_MODULE_DIR/.venv-reward/bin/python}"
RL_REWARD_SETUP=legacy
RL_MODEL_ARG=
RL_MODELS=
for RL_ARG in "$@"; do
    if [[ "$RL_MODEL_ARG" == --models ]]; then
        RL_MODELS="$RL_ARG"
    elif [[ "$RL_ARG" == --models=* ]]; then
        RL_MODELS="${RL_ARG#--models=}"
    fi
    RL_MODEL_ARG="$RL_ARG"
done
if [[ ",${RL_MODELS:-}," == *,hpsv3_plus_plus,* ]]; then
    RL_REWARD_PYTHON="${LIGHTX2V_HPSV3_PLUS_PLUS_PYTHON:-${LIGHTX2V_REWARD_PYTHON:-$RL_MODULE_DIR/.venv-hpsv3-plus-plus/bin/python}}"
    RL_REWARD_SETUP=hpsv3_plus_plus
fi
if [[ ! -x "$RL_REWARD_PYTHON" ]]; then
    printf 'Reward Python not found: %s\nRun: bash %s/../setup/setup_reward_env.sh %s\n' "$RL_REWARD_PYTHON" "$RL_SCRIPT_DIR" "$RL_REWARD_SETUP" >&2
    exit 1
fi

exec "$RL_REWARD_PYTHON" -m lightx2v_rl.rewards.server "$@"
