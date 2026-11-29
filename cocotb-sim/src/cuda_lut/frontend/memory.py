"""Validated, synchronous Yosys $mem_v2 IR for the hybrid simulator.

Bit vectors follow Yosys ordering (port 0 first, least significant bit first).
Unknown initial/undefined values resolve to zero under the two-state contract.
"""
from dataclasses import dataclass


def binary(value):
    return int(str(value).replace("x", "0").replace("z", "0"), 2)


@dataclass
class Memory:
    name: str
    width: int
    size: int
    abits: int
    offset: int
    rd_ports: int
    wr_ports: int
    ports: dict
    params: dict

    @property
    def read_bits(self):
        return self.ports["RD_DATA"]

    @property
    def clocks(self):
        return set(self.ports["RD_CLK"] + self.ports["WR_CLK"])

    @property
    def word_bytes(self):
        return (self.width + 7) // 8

    def flag(self, name, index):
        return (self.params.get(name, 0) >> index) & 1

    def initial_bytes(self):
        mask = (1 << self.width) - 1
        return [list(((self.params["INIT"] >> (i * self.width)) & mask)
                     .to_bytes(self.word_bytes, "little")) for i in range(self.size)]


def parse_memory(name, cell):
    p = {k: binary(v) for k, v in cell["parameters"].items() if k != "MEMID"}
    c = {k: list(v) for k, v in cell["connections"].items()}
    # OFFSET is a signed 32-bit Yosys parameter.
    offset = p["OFFSET"]
    if offset & (1 << 31):
        offset -= 1 << 32
    m = Memory(name, p["WIDTH"], p["SIZE"], p["ABITS"], offset,
               p["RD_PORTS"], p["WR_PORTS"], c, p)
    def reject(reason):
        raise ValueError(f"memory {name!r}: {reason}")
    if m.width < 1 or m.size < 1 or not 1 <= m.abits <= 31:
        reject("invalid dimensions or address width outside 1..31")
    if m.offset < 0:
        reject("negative address offsets are unsupported")
    if any(not isinstance(b, int) for b in m.read_bits):
        reject("read outputs must be driven nets")
    for prefix, count in (("RD", m.rd_ports), ("WR", m.wr_ports)):
        full = (1 << count) - 1
        if p[f"{prefix}_CLK_ENABLE"] != full or p[f"{prefix}_CLK_POLARITY"] != full:
            reject("only synchronous positive-edge ports are supported (run memory_dff)")
        if p.get(f"{prefix}_WIDE_CONTINUATION", 0):
            reject("wide continuation ports are unsupported (use memory -nowiden)")
        lengths = {"CLK": count, "ADDR": count * m.abits, "DATA": count * m.width,
                   "EN": count if prefix == "RD" else count * m.width}
        if prefix == "RD":
            lengths.update(ARST=count, SRST=count)
        for suffix, length in lengths.items():
            if len(c.get(f"{prefix}_{suffix}", [])) != length:
                reject(f"invalid {prefix}_{suffix} port length")
    if any(b != "0" for b in c["RD_ARST"]):
        reject("asynchronous read reset is unsupported")
    if any(not isinstance(b, int) for b in m.clocks):
        reject("clock ports must connect to the shared clock")
    if len(m.clocks) > 1:
        reject("multiple clock domains are unsupported")
    # Cyclic priority relations cannot define a write winner.
    done = set()
    def visit(port, stack):
        if port in stack:
            reject("cyclic write priority mask")
        if port in done:
            return
        for other in range(m.wr_ports):
            if m.flag("WR_PRIORITY_MASK", port*m.wr_ports+other):
                visit(other, stack | {port})
        done.add(port)
    for port in range(m.wr_ports):
        visit(port, set())
    return m
