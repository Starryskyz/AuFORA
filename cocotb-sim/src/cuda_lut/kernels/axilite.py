"""GPU-resident AXI-Lite master. One CUDA thread advances one simulation lane."""
import ctypes
from pathlib import Path

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        from .cuda_build import build_cuda
        _LIB = ctypes.CDLL(build_cuda(Path(__file__).with_suffix('.cu'), 'axilite'))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        _LIB.axil_prepare.argtypes = [ptr]*5 + [integer,integer,ptr]
        _LIB.axil_observe.argtypes = [ptr]*6 + [integer,integer,integer,ptr]
        _LIB.axil_prepare.restype = _LIB.axil_observe.restype = integer
    return _LIB


class CudaAxiLiteMaster:
    def __init__(self, code, base, layout, reset_cycles, timeout, device):
        import torch
        self.torch, self.layout, self.timeout = torch, layout, timeout
        self.batch, self.slots = code.shape[:2]
        self.code = torch.tensor(code, dtype=torch.int64, device=device)
        self.base = torch.tensor(base, dtype=torch.int8, device=device)
        self.inputs = torch.empty_like(self.base)
        self.meta = torch.tensor(layout.meta, dtype=torch.int32, device=device)
        self.state = torch.zeros((self.batch,8), dtype=torch.int64, device=device)
        self.state[:,5] = reset_cycles
        self.records = torch.zeros((self.batch,self.slots,4), dtype=torch.int64, device=device)
        self.rows = torch.arange(self.batch, device=device)
        _lib()

    def _stream(self):
        return self.torch.cuda.current_stream(self.inputs.device).cuda_stream

    def prepare(self):
        err = _lib().axil_prepare(self.inputs.data_ptr(), self.base.data_ptr(), self.code.data_ptr(),
            self.state.data_ptr(), self.meta.data_ptr(), self.batch, self.slots, self._stream())
        if err:
            raise RuntimeError(f"AXI-Lite prepare CUDA error {err}")
        return self.inputs

    def observe(self, outputs):
        outputs = outputs.contiguous()
        err = _lib().axil_observe(self.inputs.data_ptr(), outputs.data_ptr(), self.code.data_ptr(),
            self.state.data_ptr(), self.records.data_ptr(), self.meta.data_ptr(), self.batch,
            self.slots, self.timeout, self._stream())
        if err:
            raise RuntimeError(f"AXI-Lite observe CUDA error {err}")

    def finished(self):
        op = self.code[self.rows,self.state[:,0],0]
        return bool(((self.state[:,5] == 0) & ((self.state[:,7] != 0) | (op == 0))).all().item())

    def snapshot(self):
        return self.records.cpu().numpy().copy(), int(self.state[0,6].item())
