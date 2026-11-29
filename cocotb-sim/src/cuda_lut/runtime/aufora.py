"""Run AuFORA's existing generated Python kernels on the CUDA LUT bus backend."""
from pathlib import Path
import importlib
import sys

from ..frontend.hybrid import parse_hybrid_netlist,build_hybrid_plan
from ..frontend.aufora import prepare_aufora_model
from .hybrid import HybridSim
from .session import SimulationSession


class AuFORABackend:
    def __init__(self,aufora,*,batch=1,device='cuda',yosys=None,
                 build_dir=None,rebuild=False,quantum=16,graphs=True,max_cycles=1000000):
        self.root=Path(aufora).resolve();self.batch=batch
        self.runtimes=[]
        self.server=self.root/'cocotb-sim/server'
        for path in (self.server,self.root/'cocotb-sim/workspace'):
            if str(path) not in sys.path:sys.path.insert(0,str(path))
        self.runtime_module=importlib.import_module('test_runif')
        self.scheduler_module=importlib.import_module('sim_scheduler')
        target=prepare_aufora_model(self.root,build_dir=build_dir,yosys=yosys,rebuild=rebuild)
        self.plan=build_hybrid_plan(parse_hybrid_netlist(target,'AuFORAWithAXI'))
        self.sim=HybridSim(self.plan,batch,device=device)
        self.session=SimulationSession(self.sim,quantum=quantum,graphs=graphs,
            scheduler_module=self.scheduler_module,max_cycles=max_cycles)
        self.session.reset(4)
    def run(self,function,args_per_lane):
        if len(args_per_lane)!=self.batch:raise ValueError('one argument tuple per batch lane required')
        module=self.runtime_module
        reg=self.root/'cocotb-sim/circuits/axilite_spec.json'
        arch=self.root/'cocotb-sim/circuits/aufora_cgra_adg.json'
        async def lane_run(lane,args):
            axi=self.session.axi(lane);axil=self.session.axil(lane)
            runtime=module.DeviceRuntime(None,axi,axil,axi.write_if.max_burst_size)
            self.runtimes.append(runtime)
            runtime.add_device(module.create_device_info_factory(reg,arch))
            await function(runtime,*args)
            await runtime.synchronize_all()
            return runtime
        async def main():
            tasks=[self.session.scheduler.start_soon(lane_run(i,args)) for i,args in enumerate(args_per_lane)]
            return [await task for task in tasks]
        return self.session.run(main())
