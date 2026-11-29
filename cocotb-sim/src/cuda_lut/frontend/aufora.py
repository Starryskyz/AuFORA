"""Shared synthesis and cache entrypoint for the full AuFORA CGRA."""
from pathlib import Path
import hashlib
import json

from ..kernels.cuda_build import build_root
from .hybrid import synth_hybrid


def prepare_aufora_model(aufora, *, build_dir=None, yosys=None, rebuild=False, timeout=1800):
    root = Path(aufora).resolve()
    source = root / 'cocotb-sim/circuits/AuFORAWithAXI.v'
    if not source.is_file():
        raise FileNotFoundError(f'AuFORA RTL not found: {source}; set --aufora or AUFORA_ROOT')
    directory = Path(build_dir).resolve() if build_dir is not None else build_root() / 'model'
    target = directory / 'AuFORAWithAXI_hybrid_hier.json'
    manifest = target.with_suffix('.manifest.json')
    frontend = Path(__file__).with_name('hybrid.py')
    signature = dict(rtl_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                     frontend_sha256=hashlib.sha256(frontend.read_bytes()).hexdigest(),
                     top='AuFORAWithAXI', lut_width=6, hierarchical=True)
    try:
        cached = json.loads(manifest.read_text())
    except (OSError, ValueError):
        cached = None
    if rebuild or not target.is_file() or cached != signature:
        synth_hybrid(source, 'AuFORAWithAXI', outdir=directory, yosys=yosys,
                     hierarchical=True, timeout=timeout)
        manifest.write_text(json.dumps(signature, indent=2) + '\n')
    return target
