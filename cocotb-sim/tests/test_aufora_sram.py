"""Differential checks for SRAM modules in the supplied AuFORA RTL."""
from pathlib import Path
import os
import shutil
import subprocess
import numpy as np
import pytest
from cuda_lut.frontend.hybrid import compile_hybrid
from cuda_lut.frontend.tools import resolve_yosys
from cuda_lut.runtime.hybrid import NumpyHybridSim, HybridSim

AUFORA = Path(os.environ.get('AUFORA_ROOT',Path(__file__).resolve().parents[2])).resolve()
try:
    YOSYS = resolve_yosys()
except FileNotFoundError:
    YOSYS = None

def icarus_trace(src, nl, u, tmp_path, clock="clk", return_known=False):
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        pytest.skip("Icarus required")
    cycles, batch, ni = u.shape
    lines = ["module tb; reg clk=0;"]
    for b in range(batch):
        lines += [f"reg [{ni-1}:0] u{b};"]
        connections = [f".{clock}(clk)"]
        offset = 0
        for name, bits in nl.inputs:
            if name == clock:
                continue
            connections.append(f".{name}(u{b}[{offset} +: {len(bits)}])")
            offset += len(bits)
        for name, bits in nl.outputs:
            lines.append(f"wire [{len(bits)-1}:0] {name}{b};")
            connections.append(f".{name}({name}{b})")
        lines.append(f"{nl.name} dut{b}({', '.join(connections)});")
    lines.append("initial begin")
    for cycle in range(cycles):
        for b in range(batch):
            value = ''.join(str(int(bit)) for bit in u[cycle,b,::-1])
            lines.append(f"u{b}={ni}'b{value};")
        lines.append("#2;")
        for b in range(batch):
            outputs = ','.join(f"{name}{b}" for name, _ in reversed(nl.outputs))
            lines.append(f'$display("TRACE %b", {{{outputs}}});')
        lines.append("clk=1; #2; clk=0; #1;")
    lines.extend(["$finish; end", "endmodule"])
    tb = tmp_path / "tb.v"
    tb.write_text('\n'.join(lines))
    exe = tmp_path / "sim.vvp"
    subprocess.run(["iverilog", "-g2012", "-s", "tb", "-o", str(exe), str(src), str(tb)],
                   check=True, capture_output=True, text=True)
    result = subprocess.run(["vvp", str(exe)], check=True, capture_output=True, text=True)
    rows = [line.split()[1] for line in result.stdout.splitlines() if line.startswith("TRACE ")]
    known = np.array([[bit in '01' for bit in row[::-1]] for row in rows], bool)
    known = known.reshape(cycles, batch, -1)
    values = np.array([[int(bit) if bit in '01' else 0 for bit in row[::-1]]
                       for row in rows], np.uint8).reshape(cycles, batch, -1)
    if return_known:
        return values, known
    assert known.all(), "the fully-defined RTL fixture must not produce X/Z outputs"
    return values

@pytest.mark.parametrize("top", ["TrueDualPortSRAM_32_10", "TrueDualPortSRAM_128_8"])
def test_aufora_sram_rtl(tmp_path, top):
    src = AUFORA / "cocotb-sim/circuits/AuFORAWithAXI.v"
    if not src.exists() or (not YOSYS or not Path(YOSYS).is_file()):
        pytest.skip("local AuFORA checkout and Yosys required")
    plan = compile_hybrid(src, top, outdir=tmp_path, yosys=YOSYS)
    nl = plan.nl
    assert sum(m.size*m.width for m in nl.memories) == 32768
    assert len(nl.dffs) < 32768
    B, C = 3, 32
    rng = np.random.default_rng(712)
    u = rng.integers(0, 2, (C, B, nl.n_input), dtype=np.uint8)
    col = {bit: j for j, bit in enumerate(nl.input_bits)}
    for side in ("a", "b"):
        # Frequent reads and deterministic partial writes, not just random
        # mostly-disabled read ports. Use a small address working set.
        bits = dict(nl.inputs).get(f"io_{side}_we", [])
        for j, bit in enumerate(bits):
            u[:, :, col[bit]] &= ((np.arange(C)[:, None] + j) % 3 == 0)
        bits = dict(nl.inputs)[f"io_{side}_addr"]
        for bit in bits[3:]:
            u[:, :, col[bit]] = 0
    # Fill the working set through real writes before randomized accesses.
    ports = dict(nl.inputs)
    u[:8, :, col[ports['io_a_en'][0]]] = 1
    u[:8, :, col[ports['io_b_en'][0]]] = 0
    for bit in ports['io_a_we']:
        u[:8, :, col[bit]] = 1
    for j, bit in enumerate(ports['io_a_addr']):
        u[:8, :, col[bit]] = ((np.arange(8) >> j) & 1)[:, None]
    gold, known = icarus_trace(src, nl, u, tmp_path, clock="clock", return_known=True)
    assert known[8:].sum() >= 128
    reference = NumpyHybridSim(plan, B)
    cpu = reference.run(u)
    # Chisel emits DontCare/X when a read result is invalid. Yosys may optimize
    # those branches away: only RTL-defined bits constrain the synthesized model.
    np.testing.assert_array_equal(cpu[known], gold[known])
    import torch
    if torch.cuda.is_available():
        sim = HybridSim(plan, B)
        # Split calls must preserve state; reset must restore initial SRAM.
        sim.run(u[:4])
        sim.reset()
        gpu = torch.cat([sim.run(u[:11]), sim.run(u[11:])]).cpu().numpy()
        np.testing.assert_array_equal(gpu, cpu)
        np.testing.assert_array_equal(gpu[known], gold[known])
        for name, image in reference.memories.items():
            np.testing.assert_array_equal(sim.memories[name].cpu().numpy(), image)
