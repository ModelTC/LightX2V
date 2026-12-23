#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PLATFORM=metax_cuda
exec bash "${root}/scripts/hymotion/run_hymotion.sh" "$@"
