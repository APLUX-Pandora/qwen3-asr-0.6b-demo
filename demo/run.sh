#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEMO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -x "${DEMO_ROOT}/.venv/bin/python" ]]; then
        PYTHON_BIN="${DEMO_ROOT}/.venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

cd "${DEMO_ROOT}"
exec "${PYTHON_BIN}" demo/server.py "$@"
