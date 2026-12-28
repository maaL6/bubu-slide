#!/bin/sh
# Mac và Linux: sh run.sh
cd "$(dirname "$0")" || exit 1
P=.venv/bin/python
if [ ! -x $P ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 .venv || exit 1
  else
    PY=$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)
    "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Cần Python 3.11 trở lên: https://www.python.org/downloads/"; exit 1; }
    "$PY" -m venv .venv || exit 1
  fi
fi
if ! $P -c "import torch, gliner, transformers, pypdf, google.protobuf" 2>/dev/null; then
  echo "Đang cài thư viện, chỉ cần làm một lần."
  if command -v uv >/dev/null; then uv pip install --python $P -r requirements.txt; else $P -m pip install -r requirements.txt; fi || exit 1
fi
exec $P app.py "$@"
