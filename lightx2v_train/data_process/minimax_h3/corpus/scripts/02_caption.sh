#!/usr/bin/env bash
# Cut aligned audiovisual clips and prepare the caption for every window.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
stage=preprocess
if [[ ${1:-} == --caption-only ]]; then
    stage=caption
    shift
fi
run_stage "$stage" 02_caption "$@"
