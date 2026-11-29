"""Locate the Yosys executable used to synthesize the CGRA RTL."""
import os
from pathlib import Path
import shutil


def _project_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / 'pyproject.toml').is_file() and (parent / 'src/cuda_lut').is_dir():
            return parent
    return None


def resolve_yosys(explicit=None):
    """Priority: explicit option, YOSYS, project OSS CAD Suite, then PATH."""
    requested = explicit or os.environ.get('YOSYS')
    if requested:
        executable = shutil.which(os.path.expanduser(str(requested)))
        if executable:
            return str(Path(executable).absolute())
        raise FileNotFoundError(f'Yosys executable is not available: {requested}')
    project = _project_root()
    if project is not None:
        local = project / 'oss-cad-suite/bin/yosys'
        if local.is_file() and os.access(local, os.X_OK):
            return str(local)
    executable = shutil.which('yosys')
    if executable:
        return str(Path(executable).absolute())
    raise FileNotFoundError(
        'Yosys not found. Run bash scripts/setup_yosys.sh from AuFORA/cocotb-sim, '
        'or set YOSYS=/path/to/yosys or pass --yosys /path/to/yosys.')
