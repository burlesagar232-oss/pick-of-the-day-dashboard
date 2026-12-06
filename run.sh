#!/usr/bin/env bash
# Install (first time) and launch the Pick of the Day dashboard on macOS / Linux.
# Usage: bash run.sh          (add --lan to let others on your network open it)
set -e
cd "$(dirname "$0")"
PY=python3
command -v $PY >/dev/null || { echo "Python 3 is not installed: https://www.python.org/downloads/"; exit 1; }
[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
python -m pip install -q -r requirements.txt
ADDR=127.0.0.1
[ "$1" = "--lan" ] && ADDR=0.0.0.0
echo "Starting the dashboard at http://localhost:8501 (Ctrl+C to stop)"
python -m streamlit run app.py --server.address "$ADDR"
