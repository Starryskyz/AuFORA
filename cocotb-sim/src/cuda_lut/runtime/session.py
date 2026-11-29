"""Concurrent AXI/AXI-Lite transports and virtual-time coroutine execution."""
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import math
import numpy as np

from .axi import AxiDriver,BurstWrite,BurstRead,aufora_axi_ports
from .axilite import AxiLiteDriver,Write,Read,aufora_axilite_ports
from .scheduler import CycleScheduler,Task

@dataclass
class BusResponse:
    address:int
    data:bytes=b''
    resp:int=0

@dataclass
class _Job:
    commands:list
    future:object
    decode:object

class _Transport:
    def __init__(self,session,lane,bus):
        self.session,self.lane,self.bus=session,lane,bus
        size=int(math.log2(session.axi_driver.layout.sw)) if bus=='axi' else 2
        self.write_if=SimpleNamespace(max_burst_size=size,byte_lanes=1<<size)
        self.read_if=self.write_if
    def _enqueue(self,address,commands,decode):
        f=self.session.scheduler.future()
        self.session.pending[self.bus][self.lane].append(_Job(commands,f,decode))
        return f
    def init_write(self,address,data,*,size=None,awid=0,**kwargs):
        if kwargs:raise ValueError(f'unsupported AXI write options {kwargs}')
        data=bytes(data)
        if self.bus=='axi':commands=[BurstWrite(address,data,size,awid)]
        else:
            commands=[];consumed=0
            while consumed<len(data):
                a=address+consumed;offset=a%4;count=min(4-offset,len(data)-consumed)
                value=int.from_bytes(data[consumed:consumed+count],'little')<<(offset*8)
                commands.append(Write(a-offset,value,((1<<count)-1)<<offset));consumed+=count
        return self._enqueue(address,commands,lambda result,lane:BusResponse(address,resp=0))
    async def write(self,address,data,**kwargs):return await self.init_write(address,data,**kwargs)
    async def write_byte(self,address,value):return await self.write(address,int(value).to_bytes(1,'little'))
    async def write_dword(self,address,value):return await self.write(address,int(value).to_bytes(4,'little'))
    def init_read(self,address,length,*,size=None,arid=0,**kwargs):
        if kwargs:raise ValueError(f'unsupported AXI read options {kwargs}')
        if length<0:raise ValueError('negative read length')
        if self.bus=='axi':
            commands=[BurstRead(address,length,size,arid)]
            decode=lambda result,lane:BusResponse(address,result.read(lane,0))
        else:
            count=(address%4+length+3)//4 if length else 0
            commands=[Read(address-address%4+4*j) for j in range(count)]
            def decode(result,lane):
                data=b''.join(result.read(lane,j).to_bytes(4,'little') for j in range(count))
                return BusResponse(address,data[address%4:address%4+length])
        return self._enqueue(address,commands,decode)
    async def read(self,address,length,**kwargs):return await self.init_read(address,length,**kwargs)
    async def read_dword(self,address):return int.from_bytes((await self.read(address,4)).data,'little')


class SimulationSession:
    """One shared simulation clock for concurrent bus traffic and runtime timers.

    Jobs batch into independent lane waves on each bus. AXI4 and AXI-Lite waves
    execute concurrently. Completion/readback occurs at quantum boundaries;
    graph execution contains no per-cycle CPU handshake decisions.
    """
    def __init__(self,sim,*,axi_ports=None,axil_ports=None,reset_signal='reset',
                 period_ns=2,quantum=16,transaction_timeout=100000,graphs=True,
                 scheduler_module=None,max_cycles=10000000):
        self.sim=sim;self.scheduler=CycleScheduler(period_ns);self.quantum=quantum
        if quantum<1:raise ValueError('positive quantum required')
        self.max_cycles=max_cycles;self.reset_signal=reset_signal;self.scheduler_module=scheduler_module
        self.cuda=str(getattr(sim,'device','')).startswith('cuda');self.graphs=graphs and self.cuda
        self.pending={n:[deque() for _ in range(sim.batch)] for n in ('axi','axil')}
        self.active={n:None for n in self.pending};self.cache={}
        self.history=deque(maxlen=1000);self.completed_jobs=0
        self.options={
            'axi':dict(ports=axi_ports or aufora_axi_ports(),transaction_timeout=transaction_timeout),
            'axil':dict(ports=axil_ports or aufora_axilite_ports(),transaction_timeout=transaction_timeout)}
        self.axi_driver=AxiDriver(sim,[[] for _ in range(sim.batch)],**self.options['axi'])
        self.axil_driver=AxiLiteDriver(sim,[[] for _ in range(sim.batch)],**self.options['axil'])
        self.drivers={'axi':self.axi_driver,'axil':self.axil_driver}
        ip=dict(sim.nl.inputs);imap={b:i for i,b in enumerate(sim.nl.input_bits)}
        if reset_signal not in ip or len(ip[reset_signal])!=1:raise ValueError('reset signal missing')
        self.reset_col=imap[ip[reset_signal][0]]
        self.reset_asserted=False
        if self.cuda:
            import torch
            self.inputs=torch.zeros((sim.batch,sim.nl.n_input),dtype=torch.int8,device=sim.device)
            self.capture_stream=torch.cuda.Stream(device=sim.device) if self.graphs else None
        else:self.inputs=np.zeros((sim.batch,sim.nl.n_input),np.uint8)
        self.columns={}
        for bus,driver in self.drivers.items():
            cols=sorted({imap[b] for name in driver.layout.owned for b in ip[name]})
            if self.cuda:
                import torch
                cols=torch.tensor(cols,dtype=torch.long,device=sim.device)
            self.columns[bus]=cols
        if self.graphs:self._warm()
    def axi(self,lane=0):return _Transport(self,lane,'axi')
    def axil(self,lane=0):return _Transport(self,lane,'axil')
    def _tick(self):
        self.inputs.zero_() if self.cuda else self.inputs.fill(0)
        for bus,driver in self.drivers.items():
            u=driver.master.prepare();cols=self.columns[bus]
            self.inputs[:,cols]=u[:,cols]
        self.inputs[:,self.reset_col]=int(self.reset_asserted)
        po=self.sim.step(self.inputs)
        for driver in self.drivers.values():driver.master.observe(po)
    def _warm(self):
        import torch
        with torch.cuda.device(self.sim.device):
            self._warm_body()
    def _warm_body(self):
        # Warm external CUDA modules without consuming user-visible cycles/state.
        images={n:a.clone() for n,a in self.sim.memories.items()};v=self.sim.V.clone()
        states={n:d.master.state.clone() for n,d in self.drivers.items()}
        self._tick()
        self.sim.V.copy_(v)
        for name,image in images.items():self.sim.memories[name].copy_(image)
        for n,d in self.drivers.items():d.master.state.copy_(states[n]);d.master.records.zero_()
    def advance(self,cycles):
        if self.scheduler.cycles+cycles>self.max_cycles:raise TimeoutError('simulation cycle limit exceeded')
        if self.graphs:
            import torch
            with torch.cuda.device(self.sim.device):
                key=(cycles,self.reset_asserted,*(d.master.code.data_ptr() for d in self.drivers.values()))
                graph=self.cache.get(key)
                if graph is None:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=self.capture_stream):
                        for _ in range(cycles):self._tick()
                    self.cache[key]=graph
                graph.replay()
        else:
            if self.cuda:
                import torch
                with torch.cuda.device(self.sim.device):
                    for _ in range(cycles):self._tick()
            else:
                for _ in range(cycles):self._tick()
        self.scheduler.advance(cycles)
    def reset(self,cycles=4):
        if any(self.active.values()) or any(q for queues in self.pending.values() for q in queues):
            raise RuntimeError('cannot reset with pending bus transactions')
        self.reset_asserted=True
        try:self.advance(cycles)
        finally:self.reset_asserted=False
    def _reuse(self,old,new):
        if not self.cuda:return new
        a,b=old.master,new.master
        if (a.code.shape[1]<b.code.shape[1] or
                (hasattr(a,'data') and a.data.shape[1]<b.data.shape[1])):return new
        a.code.zero_();a.code[:,:b.code.shape[1]].copy_(b.code)
        a.state.zero_();a.records.zero_();a.base.copy_(b.base)
        if hasattr(a,'data'):
            a.data.zero_();a.mask.zero_();a.read_data.zero_();a.read_resp.zero_()
            a.data[:,:b.data.shape[1]].copy_(b.data);a.mask[:,:b.mask.shape[1]].copy_(b.mask)
        new.master=a;return new
    def _start_waves(self):
        for bus,queues in self.pending.items():
            if self.active[bus] is not None or not any(queues):continue
            jobs=[q.popleft() if q else None for q in queues]
            programs=[j.commands if j else [] for j in jobs]
            cls=AxiDriver if bus=='axi' else AxiLiteDriver
            fresh=cls(self.sim,programs,**self.options[bus])
            self.drivers[bus]=self._reuse(self.drivers[bus],fresh);self.active[bus]=jobs
    def _complete_waves(self):
        for bus,jobs in list(self.active.items()):
            if jobs is None or not self.drivers[bus].master.finished():continue
            result=self.drivers[bus].result()
            for lane,job in enumerate(jobs):
                if job is None:continue
                try:
                    # Restrict error checking to this lane, preserving independence.
                    for record in result.records[lane]:
                        if record[2]>=2:
                            from .axilite import AxiLiteResult
                            AxiLiteResult(record.reshape(1,1,4),[[None]],0).check()
                    job.future.set_result(job.decode(result,lane))
                    self.completed_jobs+=1
                    self.history.append(dict(cycle=self.scheduler.cycles,bus=bus,lane=lane,
                        commands=[dict(type=type(c).__name__,address=getattr(c,'address',None),
                            length=(len(c.data) if hasattr(c,'data') and isinstance(c.data,bytes) else getattr(c,'length',None))) for c in job.commands]))
                except Exception as exc:job.future.set_exception(exc)
            self.active[bus]=None
    def run(self,coroutine):
        if self.scheduler.closing:
            coroutine.close()
            raise RuntimeError('session is closed; place multiple workloads in one root coroutine')
        context=(self.scheduler_module.use_backend(self.scheduler)
                 if self.scheduler_module is not None else nullcontext())
        with context:
            root=Task(self.scheduler,coroutine,supervised=True)
            try:
                while True:
                    self.scheduler.drain()
                    if root.done:
                        if root.error:raise root.error
                        return root.value
                    self._start_waves()
                    deadline=self.scheduler.next_deadline()
                    if not any(self.active.values()) and deadline is None:
                        raise RuntimeError('runtime deadlock: no bus work or simulation timers')
                    count=min(self.quantum,max(1,deadline-self.scheduler.cycles)) if deadline is not None else self.quantum
                    self.advance(count);self._complete_waves()
            finally:self.scheduler.close()
