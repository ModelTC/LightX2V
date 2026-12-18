#!/usr/bin/env bash
set -euo pipefail

venv_dir="${BILIBILI_MUSICDL_DIR:-/opt/musicdl}/.venv"
python -m venv --without-pip "$venv_dir"
python -m pip --python "$venv_dir/bin/python" install \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple pip musicdl==2.14.2
"$venv_dir/bin/python" -c 'from musicdl.musicdl import MusicClient'
