#!/usr/bin/env bash
# Shared local environment: native cocotb by default, CUDA LUT with --cuda.
set -euo pipefail
SIM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$SIM_ROOT/.venv"
WITH_CUDA=0
if [[ "${1:-}" == --cuda ]]; then
    WITH_CUDA=1
    shift
fi
if [[ $# != 0 ]]; then
    echo 'Usage: bash scripts/setup_env.sh [--cuda]' >&2
    exit 2
fi
cd "$SIM_ROOT"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SIM_ROOT/build/uv-cache}"
if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        uv venv --python "${PYTHON:-python3}" "$VENV_DIR"
    fi
    installer=(uv pip install --python "$VENV_DIR/bin/python")
else
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        "${PYTHON:-python3}" -m venv "$VENV_DIR"
    fi
    if ! "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
        "$VENV_DIR/bin/python" -m ensurepip --upgrade
    fi
    installer=("$VENV_DIR/bin/python" -m pip install --timeout "$UV_HTTP_TIMEOUT" --retries "$UV_HTTP_RETRIES")
fi
"${installer[@]}" -r requirements.txt
if [[ "$WITH_CUDA" == 1 ]]; then
    "${installer[@]}" --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
    "${installer[@]}" 'setuptools>=68' wheel
    "${installer[@]}" --no-build-isolation -e '.[dev]'
fi
WITH_CUDA="$WITH_CUDA" "$VENV_DIR/bin/python" - <<'PY'
import os
import cocotb
import cocotbext.axi
import numpy
print('cocotb', cocotb.__version__, 'numpy', numpy.__version__)
if os.environ['WITH_CUDA'] == '1':
    import torch
    from cuda_lut.kernels.cuda_build import cuda_home
    from cuda_lut.frontend.tools import resolve_yosys
    print('torch', torch.__version__, 'CUDA toolkit', cuda_home())
    if not torch.cuda.is_available():
        raise SystemExit('CUDA not available: check GPU access and driver compatibility')
    print('GPU', torch.cuda.get_device_name(0))
    try:
        print('Yosys', resolve_yosys())
    except FileNotFoundError:
        print('Yosys not installed: run make setup-yosys before the first synthesis')
PY
echo "[setup] activate with: source $VENV_DIR/bin/activate"
