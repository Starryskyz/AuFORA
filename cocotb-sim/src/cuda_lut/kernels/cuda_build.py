"""Find a compatible CUDA toolkit and cache standalone CUDA shared libraries."""
from pathlib import Path
import hashlib
import os
import re
import shutil
import subprocess
import tempfile


def build_root():
    """Use this checkout's build directory, or a user cache for wheel installs."""
    for parent in Path(__file__).resolve().parents:
        if (parent / 'pyproject.toml').is_file() and (parent / 'src/cuda_lut').is_dir():
            return parent / 'build'
    return Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'cuda_lut'


def cuda_home():
    import torch

    version = torch.version.cuda
    if not version:
        raise RuntimeError("cuda_lut requires a CUDA-enabled PyTorch installation")
    major = version.split(".")[0]
    explicit = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    site = Path(torch.__file__).resolve().parent.parent
    candidates = ([Path(explicit)] if explicit else [
        site / "nvidia" / f"cu{major}",
        Path(f"/usr/local/cuda-{version}"),
        Path("/usr/local/cuda"),
    ])
    nvcc = shutil.which("nvcc")
    if nvcc and not explicit:
        candidates.append(Path(nvcc).resolve().parent.parent)
    problems = []
    for candidate in candidates:
        compiler = candidate / "bin" / "nvcc"
        if not compiler.is_file():
            continue
        result = subprocess.run([str(compiler), "--version"], capture_output=True, text=True)
        match = re.search(r"release (\d+)\.(\d+)", result.stdout)
        if result.returncode or not match or match[1] != major:
            problems.append(f"{compiler}: does not match PyTorch CUDA {version}")
            continue
        return candidate.resolve()
    detail = "; ".join(problems)
    raise RuntimeError(
        f"Cannot find nvcc for CUDA {version}. Set CUDA_HOME to a matching toolkit. {detail}")


def build_cuda(source, stem, defines=()):
    """Cache by source, compiler version/path, architecture and build options."""
    source = Path(source)
    home = cuda_home()
    compiler = home / "bin" / "nvcc"
    version = subprocess.check_output([str(compiler), "--version"])
    arch = os.environ.get("TENSORLUT4CGRA_CUDA_ARCH", "sm_89")
    if not re.fullmatch(r"sm_\d+[a-z]?", arch):
        raise ValueError("TENSORLUT4CGRA_CUDA_ARCH must be an nvcc architecture such as sm_89")
    flags = [f"-arch={arch}", "-ccbin", os.environ.get("CXX", "g++"), "-O3",
             "--shared", "-Xcompiler", "-fPIC", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
             f"-I{home / 'include'}", *[f"-D{d}" for d in defines]]
    digest = hashlib.sha256(source.read_bytes() + version + str(home).encode()
                            + repr(flags).encode()).hexdigest()[:16]
    default_cache = build_root() / 'cuda'
    cache = Path(os.environ.get("TENSORLUT4CGRA_CACHE_DIR", default_cache))
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{stem}_{digest}.so"
    if not target.exists():
        fd, tmp = tempfile.mkstemp(prefix=f"{stem}_", suffix=".so", dir=cache)
        os.close(fd)
        try:
            result = subprocess.run([str(compiler), *flags, str(source), "-o", tmp],
                                    capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"nvcc build failed ({compiler}):\n{result.stderr[-6000:]}")
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return str(target)
