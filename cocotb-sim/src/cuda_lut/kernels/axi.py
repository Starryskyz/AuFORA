"""CUDA-resident AXI4 INCR burst protocol state."""
import ctypes
from pathlib import Path

_LIB=None
def _lib():
    global _LIB
    if _LIB is None:
        from .cuda_build import build_cuda
        _LIB=ctypes.CDLL(build_cuda(Path(__file__).with_suffix('.cu'),'axi'))
        p,i=ctypes.c_void_p,ctypes.c_int
        _LIB.axi_prepare.argtypes=[p]*7+[i]*3+[p]
        _LIB.axi_observe.argtypes=[p]*8+[i]*4+[p]
        _LIB.axi_prepare.restype=_LIB.axi_observe.restype=i
    return _LIB


class CudaAxiMaster:
    def __init__(self,code,data,mask,base,L,reset_cycles,timeout,device):
        import torch
        self.torch,self.layout,self.timeout=torch,L,timeout
        self.batch,self.slots=code.shape[:2];self.beats=data.shape[1]
        def tensor(a,dtype):return torch.tensor(a,dtype=dtype,device=device)
        self.code=tensor(code,torch.int64);self.data=tensor(data,torch.uint8)
        self.mask=tensor(mask,torch.uint8);self.base=tensor(base,torch.int8)
        self.meta=tensor(L.meta,torch.int32);self.inputs=torch.empty_like(self.base)
        self.state=torch.zeros((self.batch,10),dtype=torch.int64,device=device);self.state[:,8]=reset_cycles
        self.records=torch.zeros((self.batch,self.slots,4),dtype=torch.int64,device=device)
        self.read_data=torch.zeros_like(self.data)
        self.read_resp=torch.zeros((self.batch,self.beats),dtype=torch.uint8,device=device)
        self.rows=torch.arange(self.batch,device=device)
        _lib()
    def _stream(self):return self.torch.cuda.current_stream(self.inputs.device).cuda_stream
    def prepare(self):
        arrays=(self.inputs,self.base,self.code,self.data,self.mask,self.state,self.meta)
        err=_lib().axi_prepare(*[a.data_ptr() for a in arrays],self.batch,self.slots,self.beats,self._stream())
        if err:raise RuntimeError(f'AXI prepare CUDA error {err}')
        return self.inputs
    def observe(self,outputs):
        outputs=outputs.contiguous()
        arrays=(self.inputs,outputs,self.code,self.state,self.records,self.read_data,self.read_resp,self.meta)
        err=_lib().axi_observe(*[a.data_ptr() for a in arrays],self.batch,self.slots,self.beats,self.timeout,self._stream())
        if err:raise RuntimeError(f'AXI observe CUDA error {err}')
    def finished(self):
        op=self.code[self.rows,self.state[:,0],0]
        return bool(((self.state[:,8]==0)&((self.state[:,7]!=0)|(op==0))).all().item())
    def snapshot(self):
        return (self.records.cpu().numpy().copy(),int(self.state[0,6].item()),
                self.read_data.cpu().numpy().copy(),self.read_resp.cpu().numpy().copy())
