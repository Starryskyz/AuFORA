#!/usr/bin/env python3
"""Run a workspace/benchmarks adapter on the CUDA LUT CGRA simulator."""
import argparse
import importlib
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cuda_lut.runtime.aufora import AuFORABackend


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', default='gemm', help='module name in workspace/benchmarks/')
    parser.add_argument('--aufora', default=os.environ.get('AUFORA_ROOT', str(ROOT.parent)))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--concurrent', action='store_true')
    parser.add_argument('--quantum', type=int, default=16)
    parser.add_argument('--max-cycles', type=int, default=200000)
    parser.add_argument('--yosys')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--no-graphs', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--inputs', help='optional NPZ; each array starts with (batch, jobs) axes')
    parser.add_argument('--report')
    args = parser.parse_args()
    if args.batch < 1 or args.jobs < 1:
        parser.error('positive batch/jobs required')
    if not args.benchmark.isidentifier():
        parser.error('--benchmark must be a module name, such as gemm')
    if not (args.device == 'cuda' or (args.device.startswith('cuda:') and args.device[5:].isdigit())):
        parser.error('--device must be cuda or cuda:N')
    return args


def make_cases(benchmark, args):
    shared = None
    if args.inputs:
        with np.load(args.inputs, allow_pickle=False) as data:
            shared = {key: data[key].copy() for key in data.files}
        if any(value.shape[:2] != (args.batch, args.jobs) for value in shared.values()):
            raise ValueError('input arrays must start with (batch, jobs) axes')
    rng = np.random.default_rng(args.seed)
    cases = []
    for lane in range(args.batch):
        lane_cases = []
        for job in range(args.jobs):
            kwargs = {} if shared is None else {'inputs': {k: v[lane, job] for k, v in shared.items()}}
            lane_cases.append(benchmark.make_case(rng, **kwargs))
        cases.append(lane_cases)
    return cases


def validate(cases):
    results = []
    for lane, lane_cases in enumerate(cases):
        for job, (_, check) in enumerate(lane_cases):
            try:
                result = dict(check() or {})
                result['passed'] = bool(result.get('passed', True)) and result.get('mismatches', 0) == 0
            except AssertionError as error:
                result = {'passed': False, 'error': str(error)}
            results.append(dict(lane=lane, job=job, **result))
    return results



def main():
    args = arguments()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    if not args.verbose:
        logging.disable(logging.INFO)
    started = time.monotonic()
    workspace = Path(args.aufora).resolve() / 'cocotb-sim'
    sys.path[:0] = [str(workspace/'workspace'), str(workspace/'server'),
                   str(workspace.parent/'benchmark'/args.benchmark)]
    benchmark = importlib.import_module(f'benchmarks.{args.benchmark}')
    cases = make_cases(benchmark, args)
    backend = AuFORABackend(args.aufora, batch=args.batch, device=args.device,
                           yosys=args.yosys, build_dir=ROOT/'build/model', rebuild=args.rebuild,
                           quantum=args.quantum, graphs=not args.no_graphs, max_cycles=args.max_cycles)
    timings = [[] for _ in cases]

    async def workload(runtime, lane):
        if args.concurrent:
            tasks = [backend.session.scheduler.start_soon(benchmark.kernel(runtime, *inputs))
                     for inputs, _ in cases[lane]]
            for task in tasks:
                await task
        else:
            for inputs, _ in cases[lane]:
                before = time.monotonic()
                await benchmark.kernel(runtime, *inputs)
                await runtime.synchronize_all()
                timings[lane].append(time.monotonic() - before)

    execution_start = time.monotonic()
    backend.run(workload, [(lane,) for lane in range(args.batch)])
    execution_seconds = time.monotonic() - execution_start
    results = validate(cases)
    released = all(manager.tile_num_idle == manager.device.tile_num and
                   manager.cfg_spm_idle == manager.device.config_end_address-manager.device.config_start_address
                   for runtime in backend.runtimes for manager in runtime._device_managers)
    report = dict(benchmark=args.benchmark, backend='cuda', device=args.device, batch=args.batch,
                  jobs=args.jobs, concurrent=args.concurrent, seed=args.seed, graphs=not args.no_graphs,
                  quantum=args.quantum, cycles=backend.session.scheduler.cycles,
                  setup_seconds=execution_start-started, simulation_seconds=execution_seconds,
                  wall_seconds=time.monotonic()-started, job_seconds=None if args.concurrent else timings,
                  completed_bus_jobs=backend.session.completed_jobs, resources_released=released,
                  results=results, passed=released and all(result['passed'] for result in results))
    path = Path(args.report) if args.report else ROOT/f'build/{args.benchmark}_result.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if not report['passed']:
        raise SystemExit(f'{args.benchmark} output mismatch or resources not released')


if __name__ == '__main__':
    main()
