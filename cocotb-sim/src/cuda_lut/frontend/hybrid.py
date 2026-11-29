"""Memory-preserving synthesis. Deliberately never invokes memory_map."""
from pathlib import Path
import re
import subprocess

from .netlist import parse_netlist
from .tools import resolve_yosys


def _quote(path):
    return '"' + str(path).replace('\\', '\\\\').replace('"', '\\"') + '"'


def synth_hybrid(src, top, outdir="build/hybrid", k=6, yosys=None, timeout=None,
                 hierarchical=False):
    """Lower directional, single-clock RTL to LUT/DFF/$mem_v2 JSON.

    src can be a path or a list of paths. Synchronous read ports are absorbed
    before technology mapping; asynchronous memories fail parsing explicitly.
    """
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", top):
        raise ValueError("unsupported top name")
    if not 1 <= k <= 6:
        raise ValueError("hybrid LUT width must be in 1..6")
    yosys = resolve_yosys(yosys)
    sources = [src] if isinstance(src, (str, Path)) else list(src)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    tag = f"{top}_hybrid" + ("_hier" if hierarchical else "")
    target = Path(outdir) / f"{tag}.json"
    script = f"""read_verilog -sv {' '.join(_quote(p) for p in sources)}
hierarchy -check -top {top}
proc
{'' if hierarchical else 'flatten'}
opt
memory -nomap -nowiden
opt
async2sync
techmap
opt
dfflegalize -cell $_DFF_P_ 01
techmap
abc -lut {k}
{'flatten' if hierarchical else ''}
opt_clean
write_json {_quote(target)}
"""
    log_path = Path(outdir) / f"{tag}.log"
    with log_path.open("w") as log:
        try:
            result = subprocess.run([str(yosys), "-p", script], stdout=log,
                                    stderr=subprocess.STDOUT, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"hybrid Yosys synthesis timed out; see {log_path}") from exc
    if result.returncode:
        raise RuntimeError(f"hybrid Yosys synthesis failed; see {log_path}:\n"
                           f"{log_path.read_text()[-4000:]}")
    return str(target)


def parse_hybrid_netlist(path, top=None):
    nl = parse_netlist(path, top, allow_memories=True)
    primary = {b for _, bits in nl.inputs for b in bits}
    if not nl.clock_bits.issubset(primary) or any(not isinstance(ff.clk, int) for ff in nl.dffs):
        raise ValueError("hybrid SRAM clocks must connect directly to a primary input")
    driven = set(nl.input_bits) | set(nl.state_bits) | {lut.out for lut in nl.luts}
    for mem in nl.memories:
        for bit in mem.read_bits:
            if bit in driven:
                raise ValueError(f"memory {mem.name!r} read output has multiple drivers")
            driven.add(bit)
    return nl


def build_hybrid_plan(nl):
    from ..ir.plan import SimPlan, _layer_luts
    return SimPlan(mode="HYBRID_SRAM", nl=nl, layers=_layer_luts(nl))


def compile_hybrid(src, top, **kwargs):
    return build_hybrid_plan(parse_hybrid_netlist(synth_hybrid(src, top, **kwargs), top))
