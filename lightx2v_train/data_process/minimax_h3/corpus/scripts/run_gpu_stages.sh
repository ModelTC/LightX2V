#!/usr/bin/env bash
# Run once on each GPU host, passing its distinct node rank.
set -euo pipefail
if [[ ! ${1:-} =~ ^(0|[1-9][0-9]*)$ || $# -gt 2 || ( $# -eq 2 && ${2:-} != --from-caption ) ]]; then
    echo 'Usage: bash run_gpu_stages.sh NODE_RANK [--from-caption]' >&2
    exit 2
fi
export CORPUS_NUM_NODES=${CORPUS_NUM_NODES:-2}
export CORPUS_NODE_RANK=$1
stages=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${2:-} == --from-caption ]]; then
    bash "$stages/02_caption.sh" --caption-only
else
    bash "$stages/02_caption.sh"
fi
bash "$stages/03_rewrite.sh"
bash "$stages/04_score.sh"
