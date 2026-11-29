"""Stateful LUT + byte-packed SRAM simulation, sampled before each rising edge.

SRAM contents stay outside the Boolean net buffer. Each RAM reads old contents
before writes; all accesses sample old read-output/DFF state, even across RAMs.
"""
import numpy as np

from ..frontend.netlist import _const_val
from ..reference.interp import _lut_table_array, po_bits


def _columns(nl):
    state = list(nl.state_bits) + [b for m in nl.memories for b in m.read_bits]
    col = {}
    for b in state + nl.input_bits + [lut.out for lut in nl.luts]:
        col.setdefault(b, len(col))
    zero, one = len(col), len(col) + 1
    def index(b):
        c = _const_val(b)
        return col[b] if c is None else (one if c else zero)
    return col, index, zero, one, state


class NumpyHybridSim:
    """CPU reference, also usable without a GPU. run() preserves state by default.

    Unknown initialization, undefined read collisions and unordered write
    collisions resolve to zero. Out-of-range reads return zero; writes are ignored.
    Memory images are byte-packed arrays of shape (batch, size, ceil(width/8)).
    """
    def __init__(self, plan, batch):
        if batch < 1:
            raise ValueError("batch must be positive")
        self.plan, self.nl, self.batch = plan, plan.nl, batch
        self.col, self.index, self.ZERO, self.ONE, self.all_state = _columns(self.nl)
        self.input_cols = [self.index(b) for b in self.nl.input_bits]
        self.output_cols = [self.index(b) for _, _, b in po_bits(self.nl)]
        self.state_cols = [self.index(b) for b in self.nl.state_bits]
        self.next_cols = [self.index(ff.d) for ff in self.nl.dffs]
        self.tables = {lut.name: _lut_table_array(lut) for lut in self.nl.luts}
        self.V = np.zeros((batch, self.ONE + 1), np.uint8)
        self.memories = {}
        self.reset()

    def reset(self):
        """Restart all instances from RTL initialization (unknown bits become zero)."""
        self.V.fill(0)
        self.V[:, self.ONE] = 1
        for b, value in self.nl.state_init.items():
            self.V[:, self.index(b)] = value
        self.memories = {
            m.name: np.broadcast_to(np.array(m.initial_bytes(), np.uint8),
                                   (self.batch, m.size, m.word_bytes)).copy()
            for m in self.nl.memories}
        for m in self.nl.memories:
            for j, b in enumerate(m.read_bits):
                self.V[:, self.index(b)] = m.flag("RD_INIT_VALUE", j)

    def _bits(self, bits):
        return self.V[:, [self.index(b) for b in bits]]

    def _address(self, bits):
        return (self._bits(bits).astype(np.int64) * (1 << np.arange(len(bits)))).sum(1)

    def _logic(self):
        for layer in self.plan.layers:
            for lut in layer:
                self.V[:, self.index(lut.out)] = self.tables[lut.name][self._address(lut.inputs)]

    def _memory_next(self, m):
        p, W, A = m.ports, m.width, m.abits
        rows = np.arange(self.batch)
        image = self.memories[m.name]
        wa = [self._address(p["WR_ADDR"][i*A:(i+1)*A]) - m.offset
              for i in range(m.wr_ports)]
        we = [self._bits(p["WR_EN"][i*W:(i+1)*W]).copy() for i in range(m.wr_ports)]
        wd = [self._bits(p["WR_DATA"][i*W:(i+1)*W]).copy() for i in range(m.wr_ports)]

        def winners(addr, bit):
            active = [(wa[i] == addr) & (wa[i] >= 0) & (wa[i] < m.size)
                      & (we[i][:, bit] != 0) for i in range(m.wr_ports)]
            effective = []
            for i in range(m.wr_ports):
                suppressed = np.zeros(self.batch, bool)
                for j in range(m.wr_ports):
                    if m.flag("WR_PRIORITY_MASK", j*m.wr_ports+i):
                        suppressed |= active[j]
                effective.append(active[i] & ~suppressed)
            count = np.sum(effective, axis=0) if effective else np.zeros(self.batch, int)
            value = np.zeros(self.batch, np.uint8)
            for i in range(m.wr_ports):
                value = np.where(effective[i] & (count == 1), wd[i][:, bit], value)
            return active, effective, count, value

        rd = self._bits(m.read_bits).copy()
        for r in range(m.rd_ports):
            addr = self._address(p["RD_ADDR"][r*A:(r+1)*A]) - m.offset
            valid = (addr >= 0) & (addr < m.size)
            safe = np.clip(addr, 0, m.size-1)
            en = self._bits([p["RD_EN"][r]])[:, 0] != 0
            srst = self._bits([p["RD_SRST"][r]])[:, 0] != 0
            for bit in range(W):
                value = np.where(valid, (image[rows, safe, bit//8] >> (bit%8)) & 1, 0)
                active, effective, count, forwarded = winners(addr, bit)
                transparent = np.zeros(self.batch, bool)
                collision_x = np.zeros(self.batch, bool)
                for w in range(m.wr_ports):
                    if m.flag("RD_TRANSPARENCY_MASK", r*m.wr_ports+w):
                        transparent |= effective[w]
                    if m.flag("RD_COLLISION_X_MASK", r*m.wr_ports+w):
                        collision_x |= active[w]
                value = np.where(transparent, forwarded, value)
                value = np.where(collision_x, 0, value)
                value = np.where(en, value, rd[:, r*W+bit])
                reset = srst & (en | (not m.flag("RD_CE_OVER_SRST", r)))
                rd[:, r*W+bit] = np.where(reset, m.flag("RD_SRST_VALUE", r*W+bit), value)

        # Do not mutate image until every read port has sampled old contents.
        writes = []
        for w in range(m.wr_ports):
            valid = (wa[w] >= 0) & (wa[w] < m.size)
            for bit in range(W):
                _, _, count, value = winners(wa[w], bit)
                mask = valid & (we[w][:, bit] != 0) & (count > 0)
                writes.append((wa[w], bit, mask, value))
        return rd, writes

    def step(self, inputs):
        u = np.asarray(inputs, dtype=np.uint8)
        if u.shape != (self.batch, self.nl.n_input) or np.any(u > 1):
            raise ValueError(f"expected binary inputs {(self.batch, self.nl.n_input)}")
        self.V[:, self.input_cols] = u
        self._logic()
        out = self.V[:, self.output_cols].copy()
        dff = self.V[:, self.next_cols].copy()
        pending = [(m, *self._memory_next(m)) for m in self.nl.memories]
        for m, _, writes in pending:
            image = self.memories[m.name]
            for addr, bit, mask, value in writes:
                rows = np.flatnonzero(mask)
                a = addr[rows]
                old = image[rows, a, bit//8]
                image[rows, a, bit//8] = (old & np.uint8(255 ^ (1 << (bit%8)))) | (value[rows] << (bit%8))
        self.V[:, self.state_cols] = dff
        for m, rd, _ in pending:
            self.V[:, [self.index(b) for b in m.read_bits]] = rd
        return out

    def run(self, inputs, *, reset=False):
        u = np.asarray(inputs, dtype=np.uint8)
        if u.ndim != 3 or u.shape[1:] != (self.batch, self.nl.n_input):
            raise ValueError("inputs must have shape (cycles, batch, n_input)")
        if reset:
            self.reset()
        if not len(u):
            return np.empty((0, self.batch, len(self.output_cols)), np.uint8)
        return np.stack([self.step(t) for t in u])


class HybridSim:
    """CUDA LUT logic with byte-packed SRAM and pre-edge output sampling.

    run() / step() preserve state. Output samples are before the edge, matching
    the CPU differential-reference convention. No per-cycle host
    readback occurs in run(); GPU synchronization is the caller's responsibility.
    """
    def __init__(self, plan, batch, device="cuda"):
        import torch
        from ..kernels.sram import CudaMemory, CudaMemoryGroup
        if batch < 1:
            raise ValueError("batch must be positive")
        self.torch, self.plan, self.nl = torch, plan, plan.nl
        self.batch, self.device = batch, device
        if torch.device(device).type != "cuda":
            raise ValueError("HybridSim requires CUDA; use NumpyHybridSim for CPU")
        self.col, self.index, self.ZERO, self.ONE, state = _columns(self.nl)
        def cols(bits):
            return torch.tensor([self.index(b) for b in bits], dtype=torch.long, device=device)
        self.input_cols = cols(self.nl.input_bits)
        self.output_cols = cols([b for _, _, b in po_bits(self.nl)])
        self.state_cols = cols(self.nl.state_bits)
        self.next_cols = cols([ff.d for ff in self.nl.dffs])
        self.init_cols = cols(list(self.nl.state_init))
        self.init_values = torch.tensor(list(self.nl.state_init.values()),dtype=torch.int8,device=device)
        self.V = torch.zeros((batch, self.ONE+1), dtype=torch.int8, device=device)
        self.rams = [CudaMemory(m, batch, self.index, device) for m in self.nl.memories]
        self.sram = CudaMemoryGroup(self.rams, device)
        self.memories = {ram.m.name: ram.image for ram in self.rams}
        from ..kernels import lut_cuda
        self.lut_cuda = lut_cuda
        self.logic = []
        for layer in plan.layers:
            ins = np.zeros((len(layer), 6), np.int32)
            tables = []
            for i, lut in enumerate(layer):
                ins[i, :lut.width] = [self.index(b) for b in lut.inputs]
                tables.append(int(lut.table, 2))
            self.logic.append((
                torch.tensor(ins.reshape(-1), dtype=torch.int32, device=device),
                cols([lut.out for lut in layer]).to(torch.int32),
                torch.tensor([lut.width for lut in layer], dtype=torch.uint8, device=device),
                torch.tensor(np.array(tables, np.uint64).view(np.int64), device=device)))
        self.reset()

    def reset(self):
        self.V.zero_()
        self.V[:, self.ONE] = 1
        self.V[:, self.init_cols] = self.init_values
        for ram in self.rams:
            ram.reset(self.V)

    def _step(self, u):
        self.V[:, self.input_cols] = u
        for layer in self.logic:
            self.lut_cuda.eval_layer(self.V, *layer)
        out = self.V[:, self.output_cols].clone()
        dff = self.V[:, self.next_cols].clone()
        self.sram.sample_write(self.V)
        self.V[:, self.state_cols] = dff
        self.sram.commit(self.V)
        return out

    def step(self, inputs):
        with self.torch.cuda.device(self.device):
            u = self.torch.as_tensor(inputs, dtype=self.torch.int8, device=self.device)
            if tuple(u.shape) != (self.batch, self.nl.n_input):
                raise ValueError("inputs must have shape (batch, n_input)")
            return self._step(u)

    def run(self, inputs, *, reset=False):
        with self.torch.cuda.device(self.device):
            t = self.torch
            u = t.as_tensor(inputs, dtype=t.int8, device=self.device)
            if u.ndim != 3 or tuple(u.shape[1:]) != (self.batch, self.nl.n_input):
                raise ValueError("inputs must have shape (cycles, batch, n_input)")
            if reset:
                self.reset()
            if not len(u):
                return t.empty((0, self.batch, len(self.output_cols)), dtype=t.int8, device=self.device)
            return t.stack([self._step(cycle) for cycle in u])
