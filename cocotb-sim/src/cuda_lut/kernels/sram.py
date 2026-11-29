"""Byte-packed CUDA memory storage; no SRAM cells enter the Boolean LUT plan."""
import ctypes
from pathlib import Path
import numpy as np

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        from .cuda_build import build_cuda
        _LIB = ctypes.CDLL(build_cuda(Path(__file__).with_suffix(".cu"), "sram"))
        signature = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        for name in ("sram_read", "sram_write"):
            fn = getattr(_LIB, name)
            fn.argtypes = signature
            fn.restype = ctypes.c_int
        for name in ("sram_sample_write_group", "sram_commit_group"):
            fn = getattr(_LIB, name)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            fn.restype = ctypes.c_int
    return _LIB


class CudaMemory:
    def __init__(self, memory, batch, index, device):
        import torch
        self.m, self.batch, self.torch = memory, batch, torch
        m, p = memory, memory.ports
        # Descriptor layout is mirrored by Desc in sram.cu.
        desc = [m.width, m.size, m.abits, m.offset, m.rd_ports, m.wr_ports, m.word_bytes]
        for name in ("RD_EN", "RD_SRST", "RD_ADDR", "RD_DATA", "WR_EN", "WR_ADDR", "WR_DATA"):
            desc.extend(index(b) for b in p[name])
        for name, length in (("RD_CE_OVER_SRST", m.rd_ports),
                             ("RD_SRST_VALUE", m.rd_ports*m.width),
                             ("RD_TRANSPARENCY_MASK", m.rd_ports*m.wr_ports),
                             ("RD_COLLISION_X_MASK", m.rd_ports*m.wr_ports),
                             ("WR_PRIORITY_MASK", m.wr_ports*m.wr_ports)):
            desc.extend(m.flag(name, i) for i in range(length))
        self.desc = torch.tensor(desc, dtype=torch.int32, device=device)
        self.initial = torch.tensor(np.array(m.initial_bytes(), np.uint8), device=device)
        self.image = torch.empty((batch, m.size, m.word_bytes), dtype=torch.uint8, device=device)
        self.rd_cols = torch.tensor([index(b) for b in m.read_bits], dtype=torch.long, device=device)
        self.rd_initial = torch.tensor([m.flag("RD_INIT_VALUE", i) for i in range(len(m.read_bits))],
                                       dtype=torch.int8, device=device)
        self.next_read = torch.empty((batch, len(m.read_bits)), dtype=torch.int8, device=device)
        _lib()  # Compile/load before launch or optional CUDA Graph capture.

    def reset(self, V):
        self.image.copy_(self.initial.unsqueeze(0).expand_as(self.image))
        V[:, self.rd_cols] = self.rd_initial

    def _launch(self, name, V):
        stream = self.torch.cuda.current_stream(V.device).cuda_stream
        result = getattr(_lib(), name)(V.data_ptr(), self.image.data_ptr(), self.desc.data_ptr(),
                                      self.next_read.data_ptr(), self.batch, V.shape[1], stream)
        if result:
            raise RuntimeError(f"{name} failed with CUDA error {result}")

    def read(self, V):
        if self.m.rd_ports:
            self._launch("sram_read", V)

    def write(self, V):
        if self.m.wr_ports:
            self._launch("sram_write", V)

    def commit(self, V):
        V[:, self.rd_cols] = self.next_read


class CudaMemoryGroup:
    """Two launches per cycle for all memories, with a global commit boundary."""
    def __init__(self, memories, device):
        import torch
        self.memories, self.torch = list(memories), torch
        # Retain the memory objects: graph replays use these stable pointers.
        self.entries = torch.tensor(
            [[m.image.data_ptr(), m.desc.data_ptr(), m.next_read.data_ptr()]
             for m in self.memories], dtype=torch.uint64, device=device)
        _lib()

    def _launch(self, name, V):
        if not self.memories:
            return
        stream = self.torch.cuda.current_stream(V.device).cuda_stream
        result = getattr(_lib(), name)(V.data_ptr(), self.entries.data_ptr(),
                                      len(self.memories), V.shape[0], V.shape[1], stream)
        if result:
            raise RuntimeError(f"{name} failed with CUDA error {result}")

    def sample_write(self, V):
        self._launch("sram_sample_write_group", V)

    def commit(self, V):
        self._launch("sram_commit_group", V)
