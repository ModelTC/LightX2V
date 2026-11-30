#!/usr/bin/env bash
# Read the published task records and add the Omni scores to the same dataset.json.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
run_stage score 04_score "$@"
