#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PLATFORM=cambricon_mlu
exec bash "${root}/scripts/hymotion/run_hymotion.sh" "$@"
