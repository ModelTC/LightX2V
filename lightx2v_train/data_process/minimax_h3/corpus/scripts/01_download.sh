#!/usr/bin/env bash
# Download the four source datasets and build raw/sources.jsonl.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
run_stage download 01_download \
    --sources filmbench,goku,cinedance,miradata --cinedance-parts 0-12 --miradata-limit 300 "$@"
