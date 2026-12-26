#!/usr/bin/env bash
# Single-node, one process per MLU. No automatic fallback to CPU for the DiT.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -x /torch/venv3/pytorch_infer/bin/python ]]; then
    export PATH="/torch/venv3/pytorch_infer/bin:$PATH"
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PLATFORM=cambricon_mlu
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS=1
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export MAGI2_CKPT_ROOT="${MAGI2_CKPT_ROOT:-/data/models/magi2/sand-ai/MAGI-2-Dev}"
config="${MAGI2_CONFIG:-configs/magi2/magi2_dev_mlu.json}"
prompt="${PROMPT:-A small waterfall flows over mossy rocks in a sunlit forest. The camera stays still. Clear water splashes with a soft, continuous rushing sound.}"
output="${OUTPUT:-save_results/magi2_dev_t2av_mlu.mp4}"

python - <<'PY'
import os
import torch
import torch_mlu

n = int(os.environ["NPROC_PER_NODE"])
seen = torch.mlu.device_count()
if n not in (1, 2, 4, 8) or n > seen:
    raise SystemExit(f"Expected 1, 2, 4 or 8 visible MLUs. Requested {n}, found {seen}. Check driver and Docker device mapping.")
for i in range(n):
    print(f"mlu:{i}", torch.mlu.get_device_properties(i), "free GiB:", round(torch.mlu.mem_get_info(i)[0] / 2**30, 2))
PY

cmd=(torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" -m lightx2v.infer
    --model_cls magi2_dev --task t2av --model_path "$MAGI2_CKPT_ROOT"
    --config_json "$config" --prompt "$prompt" --save_result_path "$output" "$@")
if [[ "${MAGI2_HOST_CACHE:-0}" == 1 ]]; then
    exec python scripts/magi2/cache_dev_weights.py "${cmd[@]}"
fi
exec "${cmd[@]}"
