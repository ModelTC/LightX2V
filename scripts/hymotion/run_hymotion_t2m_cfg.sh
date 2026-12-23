#!/bin/bash
lightx2v_path="$(cd "$(dirname "$0")/../.." && pwd)"
model_path="${MODEL_PATH:-$lightx2v_path/weights/hymotion}"

source "$lightx2v_path/scripts/base/base.sh"
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=FP32
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

"${PYTHON_BIN:-python}" -m torch.distributed.run --standalone --nproc-per-node=2 -m lightx2v.infer \
    --model_cls hymotion --task t2m --model_path "$model_path" \
    --config_json "$lightx2v_path/configs/hymotion/hymotion_cfg.json" \
    --prompt "${PROMPT:-A person walks forward and raises both arms.}" --seed "${SEED:-42}" \
    --output_dir "${OUTPUT_DIR:-$lightx2v_path/save_results/hymotion}" "$@"
