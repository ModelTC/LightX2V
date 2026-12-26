#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NODE_RANK="${1:?Pass node rank 0 or 1.}"
shift
exec bash "$SCRIPT_DIR/train_image_16gpu.sh" "$NODE_RANK" \
    --qwen-image-2512 --algorithm longcat-geo --multi-reward --pickscore-only "$@"
