#!/usr/bin/env bash
# Cut aligned audiovisual clips and prepare the caption for every window.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
run_stage preprocess 02_caption "$@"
