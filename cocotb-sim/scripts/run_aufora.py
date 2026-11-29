#!/usr/bin/env python3
"""End-to-end AuFORA GEMM using the original DeviceRuntime and GPU bus masters."""
import argparse
import importlib
import json
import hashlib
import logging
import os
from pathlib import Path
import time
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cuda_lut.runtime.aufora import AuFORABackend

def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aufora',default=os.environ.get('AUFORA_ROOT',str(root.parent)))
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=1)
    p.add_argument('--jobs',type=int,default=1,help='GEMM invocations per lane')
    p.add_argument('--concurrent',action='store_true',help='submit jobs as concurrent streams sharing each lane')
    p.add_argument('--quantum',type=int,default=16);p.add_argument('--max-cycles',type=int,default=200000)
    p.add_argument('--yosys',default=None,help='Yosys executable; default: YOSYS, project OSS CAD Suite, then PATH')
    p.add_argument('--rebuild',action='store_true');p.add_argument('--no-graphs',action='store_true')
    p.add_argument('--verbose',action='store_true');p.add_argument('--seed',type=int,default=17)
    p.add_argument('--report',default=str(root/'build/gemm_result.json'))
    p.add_argument('--inputs',help='NPZ with int32 a,b arrays shaped (batch,jobs,32,32)')
    args=p.parse_args()
    if args.batch<1 or args.jobs<1:p.error('positive batch/jobs required')
    if not (args.device == 'cuda' or (args.device.startswith('cuda:') and args.device[5:].isdigit())):
        p.error('--device must be cuda or cuda:N')
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    # Runtime classes explicitly set DEBUG; use a global threshold for quiet runs.
    if not args.verbose:logging.disable(logging.INFO)
    t=time.monotonic();print('Loading/synthesizing full AuFORA...',flush=True)
    backend=AuFORABackend(args.aufora,batch=args.batch,device=args.device,
        yosys=args.yosys,build_dir=root/'build/model',rebuild=args.rebuild,
        quantum=args.quantum,graphs=not args.no_graphs,max_cycles=args.max_cycles)
    print(backend.plan.summary(), 'SRAM bytes/instance',sum(m.size*m.word_bytes for m in backend.plan.nl.memories),flush=True)
    gemm=importlib.import_module('gemm').gemm
    rng=np.random.default_rng(args.seed);inputs=[];expected=[]
    shared=None
    if args.inputs:
        with np.load(args.inputs,allow_pickle=False) as data:
            shared=(data['a'].copy(),data['b'].copy())
        if any(a.shape!=(args.batch,args.jobs,32,32) or a.dtype!=np.int32 for a in shared):
            raise ValueError('input arrays must be int32 (batch,jobs,32,32)')
    for lane in range(args.batch):
        jobs=[];gold=[]
        for job in range(args.jobs):
            if shared is None:
                a=rng.integers(0,10,(32,32),dtype=np.int32);b=rng.integers(0,10,(32,32),dtype=np.int32)
            else:a=shared[0][lane,job].copy();b=shared[1][lane,job].copy()
            c=np.zeros((32,32),np.int32);jobs.append((a,b,c))
            gold.append((3*(a.astype(np.int64)@b.astype(np.int64))).astype(np.int32))
        inputs.append(jobs);expected.append(gold)
    job_seconds = [[] for _ in inputs]
    async def workload(runtime,lane,jobs,timings):
        if args.concurrent:
            tasks=[backend.session.scheduler.start_soon(gemm(runtime,*job)) for job in jobs]
            for task in tasks:await task
        else:
            for job in jobs:
                started = time.monotonic()
                await gemm(runtime,*job)
                timings.append(time.monotonic()-started)
                if args.jobs > 1:
                    print(f'Lane {lane} job {len(timings)}/{args.jobs}: '
                          f'{timings[-1]:.3f}s',flush=True)
    print('Executing generated GEMM and DeviceRuntime...',flush=True)
    execution_start=time.monotonic()
    try:backend.run(workload,[(lane,jobs,job_seconds[lane]) for lane,jobs in enumerate(inputs)])
    except Exception:
        print('Last completed bus jobs:',json.dumps(list(backend.session.history)[-20:]),flush=True)
        for runtime in backend.runtimes:
            print('Runtime streams:',[(s.id,s._handler.running,s._handler.config_id_current,s._queue.qsize()) for s in runtime._streams.values()],flush=True)
        raise
    execution_seconds=time.monotonic()-execution_start
    results=[]
    for lane,jobs in enumerate(inputs):
        for job,(_,_,c) in enumerate(jobs):
            mismatches=int(np.count_nonzero(c!=expected[lane][job]))
            results.append(dict(lane=lane,job=job,mismatches=mismatches,checksum=int(c.astype(np.int64).sum())))
    resources_released=all(
        m.tile_num_idle==m.device.tile_num and m.cfg_spm_idle==m.device.config_end_address-m.device.config_start_address
        for runtime in backend.runtimes for m in runtime._device_managers)
    report=dict(device=args.device,backend='cuda',batch=args.batch,jobs=args.jobs,concurrent=args.concurrent,
                cycles=backend.session.scheduler.cycles,wall_seconds=time.monotonic()-t,
                setup_seconds=execution_start-t,simulation_seconds=execution_seconds,
                seed=args.seed,graphs=not args.no_graphs,quantum=args.quantum,
                completed_bus_jobs=backend.session.completed_jobs,resources_released=resources_released,
                rtl_sha256=hashlib.sha256((Path(args.aufora)/'cocotb-sim/circuits/AuFORAWithAXI.v').read_bytes()).hexdigest(),
                kernel_sha256=hashlib.sha256(Path(importlib.import_module('gemm').__file__).read_bytes()).hexdigest(),
                runtime_sha256=hashlib.sha256(Path(backend.runtime_module.__file__).read_bytes()).hexdigest(),
                input_sha256=(hashlib.sha256(Path(args.inputs).read_bytes()).hexdigest() if args.inputs else None),
                job_seconds=None if args.concurrent else job_seconds,
                results=results,passed=resources_released and all(r['mismatches']==0 for r in results))
    Path(args.report).parent.mkdir(parents=True,exist_ok=True)
    Path(args.report).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not report['passed']:raise SystemExit('GEMM output mismatch')

if __name__=='__main__':main()
