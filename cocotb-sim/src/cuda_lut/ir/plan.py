"""Dependency-layer plan for the CGRA LUT/SRAM model."""
from dataclasses import dataclass, field
from ..frontend.netlist import Netlist, _const_val

@dataclass
class SimPlan:
    mode: str
    nl: object
    layers: list = field(default_factory=list)

    def summary(self):
        widths = sorted({lut.width for layer in self.layers for lut in layer})
        return (f"{self.mode} n_state={self.nl.n_state} n_input={self.nl.n_input} "
                f"luts={sum(map(len, self.layers))} layers={len(self.layers)} lut_widths={widths}")

def _layer_luts(nl: Netlist) -> list:
    """Group LUTs into dependency layers over the already topo-sorted list."""
    level = {}          # net -> level at which it becomes available
    for b in nl.input_bits:
        level[b] = 0
    for b in nl.state_bits:
        level[b] = 0
    for mem in nl.memories:
        for b in mem.read_bits:
            level[b] = 0
    layers: list = []
    for lut in nl._lut_topo:
        lvl = 0
        for b in lut.inputs:
            if _const_val(b) is not None:
                continue
            lvl = max(lvl, level.get(b, 0))
        my = lvl + 1
        level[lut.out] = my
        while len(layers) < my:
            layers.append([])
        layers[my - 1].append(lut)
    return layers


