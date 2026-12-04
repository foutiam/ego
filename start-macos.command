#!/bin/zsh
set -eu
cd -- "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
  print '缺少 .venv，请先按 docs/MACOS_STATION.md 安装。'
  exit 1
fi
mkdir -p runtime/cache/matplotlib
export MPLCONFIGDIR="$PWD/runtime/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/runtime/cache"
exec .venv/bin/python -u scripts/serve_ego_capture.py --config capture.local.json "$@"
