#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON_BIN:-python}" -m unittest discover -s tests
"${PYTHON_BIN:-python}" examples/check_notebooks.py
