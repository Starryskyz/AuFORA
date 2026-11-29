"""Software AXI-Lite master: one outstanding transaction per independent lane.

Programs are data, not RTL. A CPU reference and a CUDA state machine drive the
same cycle-boundary simulator API. Handshakes sample outputs before the edge.
"""
from dataclasses import dataclass
import operator
import numpy as np


@dataclass(frozen=True)
class Write:
    address: int
    data: int
    strobe: int | None = None
    address_delay: int = 0
    data_delay: int = 0
    response_delay: int = 0


@dataclass(frozen=True)
class Read:
    address: int
    address_delay: int = 0
    response_delay: int = 0


@dataclass(frozen=True)
class Wait:
    cycles: int


INPUTS = ("awaddr", "awvalid", "wdata", "wstrb", "wvalid", "bready",
          "araddr", "arvalid", "rready")
OUTPUTS = ("awready", "wready", "bvalid", "bresp", "arready", "rvalid", "rdata", "rresp")
# State: PC, age, AW accepted, W accepted, AR accepted, reset left, cycle, stopped.
# Program: op (0=end,1=write,2=read,3=wait), addr,data,strb,AW delay,W delay,response delay,wait.
# Results: data, response, status (0=pending,1=ok,2=response error,3=timeout,4=protocol error),cycle.


def aufora_axilite_ports():
    """Directional port names on AuFORAWithAXI (not the inout test_cgra wrapper)."""
    names = {}
    for name in INPUTS + OUTPUTS + ("awprot", "arprot"):
        channel = name[:2] if name.startswith(('aw', 'ar')) else name[0]
        field = name[len(channel):]
        suffix = field if field in ("valid", "ready") else "bits_" + field
        names[name] = f"io_s_axilite_{channel}_{suffix}"
    return names


class _Layout:
    def __init__(self, nl, prefix, ports, reset_signal, reset_active_high):
        self.names = {name: f"{prefix}_{name}" for name in INPUTS + OUTPUTS + ("awprot", "arprot")}
        if ports:
            if set(ports) - set(self.names):
                raise ValueError("unknown AXI-Lite signal mapping")
            self.names.update(ports)
        ip, op = dict(nl.inputs), dict(nl.outputs)
        imap = {bit: i for i, bit in enumerate(nl.input_bits)}
        oflat = [bit for _, bits in nl.outputs for bit in bits]
        # Use port offsets, not net IDs: output aliases can legitimately repeat.
        omap, offset = {}, 0
        for name, bits in nl.outputs:
            omap[name] = list(range(offset, offset+len(bits)))
            offset += len(bits)
        self.ins, self.outs = {}, {}
        for signal in INPUTS:
            name = self.names[signal]
            if name not in ip or any(b not in imap for b in ip[name]):
                raise ValueError(f"missing directional input {name!r}")
            self.ins[signal] = [imap[b] for b in ip[name]]
        for signal in OUTPUTS:
            name = self.names[signal]
            if name not in op:
                raise ValueError(f"missing output {name!r}")
            self.outs[signal] = omap[name]
        self.aw = len(self.ins['awaddr'])
        self.dw = len(self.ins['wdata'])
        self.sw = self.dw // 8
        if not 1 <= self.aw <= 32 or self.dw != 32:
            raise ValueError("prototype requires 1..32 address bits and 32-bit AXI-Lite data")
        expected = dict(awaddr=self.aw, araddr=self.aw, wdata=self.dw, wstrb=self.sw,
                        bresp=2, rresp=2, rdata=self.dw)
        for signal, bits in (self.ins | self.outs).items():
            if len(bits) != expected.get(signal, 1):
                raise ValueError(f"unexpected width for {signal}")
        owned_bits = [b for bits in self.ins.values() for b in bits]
        if len(set(owned_bits)) != len(owned_bits):
            raise ValueError("AXI master input mappings must not overlap")
        self.owned = {self.names[n] for n in INPUTS}
        for signal in ('awprot', 'arprot'):
            name = self.names[signal]
            if name in ip:
                if len(ip[name]) != 3:
                    raise ValueError(f"unexpected width for {signal}")
                self.owned.add(name)  # protection bits are driven zero
        self.reset = -1
        if reset_signal is not None:
            if (reset_signal not in ip or len(ip[reset_signal]) != 1
                    or ip[reset_signal][0] not in imap):
                raise ValueError("reset_signal must name a one-bit input")
            self.reset = imap[ip[reset_signal][0]]
            if self.reset in owned_bits:
                raise ValueError("reset must not overlap AXI master inputs")
            self.owned.add(reset_signal)
        self.high = int(reset_active_high)
        self.ni, self.no = nl.n_input, len(oflat)
        self.meta = [self.aw, self.dw, self.sw, self.ni, self.no, self.reset, self.high]
        self.meta += [i for name in INPUTS for i in self.ins[name]]
        self.meta += [i for name in OUTPUTS for i in self.outs[name]]
        self.imap, self.input_ports = imap, ip


def _integer(value, name, maximum=None):
    if isinstance(value,(bool,np.bool_)):
        value=int(value)
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < 0 or value > (maximum if maximum is not None else (1 << 31)-1):
        raise ValueError(f"{name} is outside the supported range")
    return value


def _programs(programs, batch, layout):
    programs = [list(p) for p in programs]
    if len(programs) != batch:
        raise ValueError("provide one command list per batch lane")
    slots = max(map(len, programs), default=0) + 1
    data = np.zeros((batch, slots, 8), np.int64)
    for lane, program in enumerate(programs):
        for j, cmd in enumerate(program):
            if isinstance(cmd, Wait):
                cycles = _integer(cmd.cycles, 'wait cycles')
                if not cycles:
                    raise ValueError("Wait requires at least one cycle")
                data[lane, j, [0, 7]] = [3, cycles]
            elif isinstance(cmd, (Read, Write)):
                addr = _integer(cmd.address, 'address', (1 << layout.aw)-1)
                if addr % layout.sw:
                    raise ValueError("prototype transactions require word-aligned addresses")
                ad = _integer(cmd.address_delay, 'address_delay')
                rd = _integer(cmd.response_delay, 'response_delay')
                if isinstance(cmd, Write):
                    value = _integer(cmd.data, 'data', (1 << layout.dw)-1)
                    strobe = ((1 << layout.sw)-1 if cmd.strobe is None else
                              _integer(cmd.strobe, 'strobe', (1 << layout.sw)-1))
                    wd = _integer(cmd.data_delay, 'data_delay')
                    data[lane,j] = [1, addr, value, strobe, ad, wd, rd, 0]
                else:
                    data[lane,j] = [2, addr, 0, 0, ad, 0, rd, 0]
            else:
                raise TypeError(f"unsupported transaction {cmd!r}")
    return programs, data


class AxiLiteResponseError(RuntimeError):
    pass


class AxiLiteProtocolError(RuntimeError):
    pass


@dataclass
class AxiLiteResult:
    records: np.ndarray
    programs: list
    elapsed_cycles: int

    def read(self, lane, command):
        if not isinstance(self.programs[lane][command], Read):
            raise ValueError("command is not a read")
        if self.records[lane,command,2] != 1:
            raise RuntimeError("read did not complete successfully")
        return int(self.records[lane,command,0])

    def check(self):
        for lane, program in enumerate(self.programs):
            for cmd in range(len(program)):
                _, resp, status, cycle = self.records[lane,cmd]
                detail = f"lane {lane}, command {cmd}, cycle {cycle}"
                if status == 2:
                    raise AxiLiteResponseError(f"AXI-Lite response {resp}: {detail}")
                if status == 3:
                    raise TimeoutError(f"AXI-Lite transaction timeout: {detail}")
                if status == 4:
                    raise AxiLiteProtocolError(f"AXI-Lite response before request accepted: {detail}")


class _NumpyMaster:
    def __init__(self, code, base, layout, reset_cycles, timeout):
        self.code, self.base, self.layout, self.timeout = code, base, layout, timeout
        self.state = np.zeros((len(code), 8), np.int64)
        self.state[:,5] = reset_cycles
        self.records = np.zeros((*code.shape[:2],4), np.int64)
        self.inputs = base.copy()

    def prepare(self):
        L = self.layout
        self.inputs[:] = self.base
        def put(lane, name, value):
            for j, col in enumerate(L.ins[name]):
                self.inputs[lane,col] = (int(value) >> j) & 1
        for lane, s in enumerate(self.state):
            if s[5]:
                self.inputs[lane,L.reset] = L.high
                continue
            c = self.code[lane,s[0]]
            if s[7] or c[0] not in (1,2):
                continue
            if c[0] == 1:
                for name, value in dict(awaddr=c[1], wdata=c[2], wstrb=c[3],
                        awvalid=(not s[2] and s[1]>=c[4]),
                        wvalid=(not s[3] and s[1]>=c[5]), bready=s[1]>=c[6]).items():
                    put(lane,name,value)
            else:
                for name, value in dict(araddr=c[1], arvalid=(not s[4] and s[1]>=c[4]),
                                        rready=s[1]>=c[6]).items():
                    put(lane,name,value)
        return self.inputs

    def observe(self, po):
        L = self.layout
        def get(bits, row):
            return sum(int(row[col]) << j for j, col in enumerate(bits))
        for lane, s in enumerate(self.state):
            s[6] += 1
            if s[5]:
                s[5] -= 1
                continue
            pc, age, aw, w, ar = s[:5]
            c = self.code[lane,pc]
            if s[7] or not c[0]:
                continue
            def out(name): return get(L.outs[name], po[lane])
            def inp(name): return get(L.ins[name], self.inputs[lane])
            status, resp, value = 0, 0, 0
            if c[0] == 3:
                if age+1 >= c[7]: status = 1
            elif c[0] == 1:
                if out('bvalid') and not (aw and w):
                    status = 4
                elif out('bvalid') and inp('bready'):
                    resp = out('bresp')
                    status = 2 if resp else 1
                s[2] |= inp('awvalid') & out('awready')
                s[3] |= inp('wvalid') & out('wready')
            else:
                if out('rvalid') and not ar:
                    status = 4
                elif out('rvalid') and inp('rready'):
                    value, resp = out('rdata'), out('rresp')
                    status = 2 if resp else 1
                s[4] |= inp('arvalid') & out('arready')
            if not status and c[0] != 3 and age+1 >= self.timeout:
                status = 3
            if status:
                self.records[lane,pc] = [value,resp,status,s[6]]
                if status == 1:
                    s[:5] = [pc+1,0,0,0,0]
                else:
                    s[7] = status
            else:
                s[1] += 1

    def finished(self):
        return all(not s[5] and (s[7] or not self.code[i,s[0],0])
                   for i,s in enumerate(self.state))

    def snapshot(self):
        return self.records.copy(), int(self.state[0,6])


class AxiLiteDriver:
    """Bind a static transaction program to a stateful CPU or GPU RTL simulator.

    CUDA lanes execute the protocol entirely on-device. run_until_complete
    inspects completion once per chunk, never copies ready/valid to the CPU.
    Other DUT inputs default to zero; static_inputs can supply lane-specific values.
    """
    def __init__(self, sim, programs, *, prefix='axil', ports=None, static_inputs=None,
                 reset_signal=None, reset_cycles=0, reset_active_high=True,
                 transaction_timeout=1000):
        self.sim = sim
        self.layout = L = _Layout(sim.nl, prefix, ports, reset_signal, reset_active_high)
        reset_cycles = _integer(reset_cycles, 'reset_cycles')
        timeout = _integer(transaction_timeout, 'transaction_timeout')
        if not timeout or (reset_cycles and L.reset < 0):
            raise ValueError("positive transaction_timeout and a reset signal for reset cycles required")
        self.programs, code = _programs(programs, sim.batch, L)
        base = np.zeros((sim.batch,L.ni), np.uint8)
        if L.reset >= 0:
            base[:,L.reset] = 1-L.high
        for name, values in (static_inputs or {}).items():
            if name not in L.input_ports or name in L.owned:
                raise ValueError(f"static input {name!r} is missing or owned by the AXI master")
            bits = L.input_ports[name]
            vals = np.broadcast_to(np.asarray(values), (sim.batch,))
            vals = [_integer(v, name, (1 << len(bits))-1) for v in vals]
            for j, bit in enumerate(bits):
                if bit not in L.imap:
                    raise ValueError("static inputs cannot drive the simulator clock")
                base[:,L.imap[bit]] = [(v >> j) & 1 for v in vals]
        self.cuda = str(getattr(sim, 'device', '')).startswith('cuda')
        if self.cuda:
            from ..kernels.axilite import CudaAxiLiteMaster
            self.master = CudaAxiLiteMaster(code, base, L, reset_cycles, timeout, sim.device)
        else:
            self.master = _NumpyMaster(code, base, L, reset_cycles, timeout)

    def step(self):
        if self.cuda:
            import torch
            with torch.cuda.device(self.sim.device):
                return self._step()
        return self._step()

    def _step(self):
        inputs = self.master.prepare()
        outputs = self.sim.step(inputs)
        self.master.observe(outputs)
        return inputs, outputs

    def run(self, cycles, *, capture=False):
        cycles = _integer(cycles, 'cycles')
        ins, outs = [], []
        for _ in range(cycles):
            u, po = self.step()
            if capture:
                ins.append(u.clone() if self.cuda else u.copy())
                outs.append(po.clone() if self.cuda else po.copy())
        if capture:
            if self.cuda:
                import torch
                def stack(rows, width):
                    return (torch.stack(rows) if rows else torch.empty(
                        (0,self.sim.batch,width), dtype=torch.int8, device=self.sim.device))
            else:
                def stack(rows, width):
                    return np.stack(rows) if rows else np.empty((0,self.sim.batch,width),np.uint8)
            return stack(ins,self.layout.ni), stack(outs,self.layout.no)

    def result(self):
        records, cycles = self.master.snapshot()
        return AxiLiteResult(records[:,:-1], self.programs, cycles)

    def run_until_complete(self, max_cycles=10000, *, chunk_cycles=64, raise_on_error=True):
        maximum = _integer(max_cycles, 'max_cycles')
        chunk = _integer(chunk_cycles, 'chunk_cycles')
        if not chunk:
            raise ValueError("chunk_cycles must be positive")
        used = 0
        while not self.master.finished():
            if used >= maximum:
                raise TimeoutError("AXI-Lite program cycle budget exhausted; driver state can be resumed")
            count = min(chunk, maximum-used)
            self.run(count)
            used += count
        result = self.result()
        if raise_on_error:
            result.check()
        return result
