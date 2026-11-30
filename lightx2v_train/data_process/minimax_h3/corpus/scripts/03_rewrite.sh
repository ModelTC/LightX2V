#!/usr/bin/env bash
# Enhance the task prompts and publish the unscored dataset.json.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
run_stage rewrite 03_rewrite "$@"
