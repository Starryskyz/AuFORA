"""LUT truth tables and output layout for the CGRA CPU/GPU model."""
import numpy as np
from ..frontend.netlist import Netlist

def _lut_table_array(lut) -> np.ndarray:
    """Truth table as uint8 array indexed by integer input value (LSB = A[0])."""
    n = 1 << lut.width
    s = lut.table
    return np.array([int(s[len(s) - 1 - i]) for i in range(n)], dtype=np.uint8)


def po_bits(nl: Netlist):
    """Flatten primary outputs to a list of (port, bit_pos, net_or_const)."""
    out = []
    for pname, bits in nl.outputs:
        for pos, b in enumerate(bits):
            out.append((pname, pos, b))
    return out


