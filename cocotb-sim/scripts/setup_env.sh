#!/usr/bin/env bash
# Native cocotb/Verilator dependencies; existing .venv installations are reused.
set -euo pipefail
SIM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$SIM_ROOT/.venv"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SIM_ROOT/build/uv-cache}"
if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        uv venv --python "${PYTHON:-python3}" "$VENV_DIR"
    fi
    uv pip install --python "$VENV_DIR/bin/python" -r "$SIM_ROOT/requirements.txt"
else
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        "${PYTHON:-python3}" -m venv "$VENV_DIR"
    fi
    if ! "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
        "$VENV_DIR/bin/python" -m ensurepip --upgrade
    fi
    "$VENV_DIR/bin/python" -m pip install --timeout "$UV_HTTP_TIMEOUT" -r "$SIM_ROOT/requirements.txt"
fi
"$VENV_DIR/bin/python" - <<'PY'
import cocotb
import cocotbext.axi
import numpy
print('cocotb', cocotb.__version__, 'numpy', numpy.__version__)
PY
echo "[setup] activate with: source $VENV_DIR/bin/activate"
