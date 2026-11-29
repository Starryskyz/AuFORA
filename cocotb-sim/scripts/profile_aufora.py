#!/usr/bin/env python3
"""Diagnose CGRA polling, host synchronization and GPU cycle cost.

Example from the repository root:
python scripts/profile_aufora.py --poll-ns 100 \
    --batch 1 --profile-output build/profiling/cuda_poll100.json
Instrumentation and polling overrides exist only in this diagnostic process.
Completion-check wall time includes waiting for previously queued GPU work.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))


def gpu_load():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True)
    return result.stdout.strip().splitlines()


def microbench(backend, cycles, trace_path):
    import torch
    sim, session = backend.sim, backend.session
    V = sim.V

    def logic():
        V[:, sim.input_cols] = session.inputs
        for layer in sim.logic:
            sim.lut_cuda.eval_layer(V, *layer)

    def sram():
        sim.sram.sample_write(V)
        sim.sram.commit(V)

    def other():
        session.inputs.zero_()
        for bus, driver in session.drivers.items():
            u = driver.master.prepare()
            cols = session.columns[bus]
            session.inputs[:, cols] = u[:, cols]
        session.inputs[:, session.reset_col] = 0
        out = V[:, sim.output_cols].clone()
        dff = V[:, sim.next_cols].clone()
        V[:, sim.state_cols] = dff
        for driver in session.drivers.values():
            driver.master.observe(out)

    result = {}
    with torch.cuda.device(sim.device):
        torch.cuda.synchronize()
        stream = torch.cuda.Stream(device=sim.device)
        for name, function in [('full_cycle', session._tick), ('logic', logic),
                               ('sram', sram), ('other', other)]:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(cycles):
                    function()
            graph.replay()
            torch.cuda.synchronize()
            values = []
            for _ in range(3):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(5):
                    graph.replay()
                end.record()
                end.synchronize()
                values.append(start.elapsed_time(end) / (5 * cycles))
            result[name] = dict(ms_per_cycle=values, mean_ms_per_cycle=sum(values) / len(values))
        # One unrolled cycle is small enough to trace without recording millions
        # of kernels from the complete workload. It runs after output validation.
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function('cgra_cycle'):
                    session._tick()
                    torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace_path))
            result['trace_path'] = str(trace_path)
            kernels = defaultdict(lambda: dict(count=0, duration_us=0.0))
            for event in prof.events():
                if event.device_type == torch.autograd.DeviceType.CUDA and event.name != 'cgra_cycle':
                    row = kernels[event.name]
                    row['count'] += 1
                    row['duration_us'] += event.time_range.elapsed_us()
            result['one_cycle_gpu_events'] = sorted(
                [dict(name=k, **v) for k, v in kernels.items()],
                key=lambda row: row['duration_us'], reverse=True)
        except Exception as exc:
            result['trace_error'] = str(exc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poll-ns', type=float, default=10)
    parser.add_argument('--profile-output', type=Path, required=True)
    parser.add_argument('--sample-cycles', type=int, default=8)
    parser.add_argument('--skip-micro', action='store_true')
    parser.add_argument('--legacy-sram', action='store_true',
                        help='diagnose the previous per-memory launch path')
    parser.add_argument('--sram-grid', type=int, default=128)
    parser.add_argument('--sram-block', type=int, default=256)
    args, forwarded = parser.parse_known_args()
    if args.poll_ns <= 0 or args.sample_cycles < 1:
        parser.error('positive poll interval and sample cycles required')
    if args.sram_grid < 1 or not 1 <= args.sram_block <= 1024:
        parser.error('invalid SRAM launch dimensions')
    if (args.sram_grid, args.sram_block) != (128, 256) and not args.legacy_sram:
        parser.error('--sram-grid/--sram-block require --legacy-sram')
    from cuda_lut.runtime.aufora import AuFORABackend
    from cuda_lut.runtime.session import SimulationSession, _Transport
    from cuda_lut.runtime.scheduler import CycleScheduler
    from cuda_lut.kernels.axi import CudaAxiMaster
    from cuda_lut.kernels.axilite import CudaAxiLiteMaster
    import torch

    target = args.profile_output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.legacy_sram:
        from cuda_lut.kernels import sram
        class LegacyMemoryGroup:
            def __init__(self, memories, device):
                self.memories = list(memories)
            def sample_write(self, V):
                for ram in self.memories:
                    ram.read(V)
                for ram in self.memories:
                    ram.write(V)
            def commit(self, V):
                for ram in self.memories:
                    ram.commit(V)
        sram.CudaMemoryGroup = LegacyMemoryGroup
    if (args.sram_grid, args.sram_block) != (128, 256):
        # Diagnostic variant only: the storage/port logic is unchanged. Both
        # kernels already use grid-stride loops, so smaller grids cover all work.
        import ctypes
        from cuda_lut.kernels import sram
        from cuda_lut.kernels.cuda_build import build_cuda
        source = Path(sram.__file__).with_suffix('.cu').read_text()
        assert source.count('<<<128,256,0,stream>>>') == 2
        source = source.replace('<<<128,256,0,stream>>>',
                                f'<<<{args.sram_grid},{args.sram_block},0,stream>>>')
        # Give diagnostic kernels unique symbols so traces identify the actual
        # variant, independent of symbol binding between loaded shared libraries.
        source = source.replace('read_ram', 'diagnostic_read_ram').replace('write_ram', 'diagnostic_write_ram')
        path = target.parent / f'sram_g{args.sram_grid}_b{args.sram_block}.cu'
        path.write_text(source)
        old = sram._lib()
        library = ctypes.CDLL(build_cuda(path, 'sram_diagnostic'))
        for name in ('sram_read', 'sram_write'):
            getattr(library, name).argtypes = getattr(old, name).argtypes
            getattr(library, name).restype = getattr(old, name).restype
        sram._LIB = library

    active = False
    stats = defaultdict(lambda: dict(calls=0, wall_seconds=0.0))
    steps, reads = Counter(), Counter()
    holder = {}
    load_before = gpu_load()

    def timed(cls, name, label):
        original = getattr(cls, name)
        def wrapper(self, *a, **kw):
            if not active:
                return original(self, *a, **kw)
            start = time.perf_counter()
            try:
                return original(self, *a, **kw)
            finally:
                stats[label]['calls'] += 1
                stats[label]['wall_seconds'] += time.perf_counter() - start
        setattr(cls, name, wrapper)

    for cls, name, label in [(SimulationSession, '_start_waves', 'start_waves'),
                              (SimulationSession, '_complete_waves', 'complete_waves'),
                              (CycleScheduler, 'drain', 'scheduler_drain'),
                              (CudaAxiMaster, 'finished', 'axi_finished_wait'),
                              (CudaAxiLiteMaster, 'finished', 'axil_finished_wait'),
                              (CudaAxiMaster, 'snapshot', 'axi_readback'),
                              (CudaAxiLiteMaster, 'snapshot', 'axil_readback')]:
        timed(cls, name, label)
    original_advance = SimulationSession.advance
    def advance(self, cycles):
        if not active:
            return original_advance(self, cycles)
        steps[cycles] += 1
        previous = len(self.cache)
        start = time.perf_counter()
        value = original_advance(self, cycles)
        elapsed = time.perf_counter() - start
        key = 'advance_capture_and_replay' if len(self.cache) > previous else 'advance_cached_replay'
        stats[key]['calls'] += 1
        stats[key]['wall_seconds'] += elapsed
        return value
    SimulationSession.advance = advance
    original_read = _Transport.init_read
    def read(self, address, length, **kw):
        if active:
            reads[(self.bus, address, length)] += 1
        return original_read(self, address, length, **kw)
    _Transport.init_read = read
    original_init = AuFORABackend.__init__
    def init(self, *a, **kw):
        original_init(self, *a, **kw)
        holder['backend'] = self
        runtime_cls = self.runtime_module.DeviceRuntime
        old = runtime_cls.__init__
        def runtime_init(runtime, *a, **kw):
            old(runtime, *a, **kw)
            runtime._device_fetch_exereg_interval = args.poll_ns
        runtime_cls.__init__ = runtime_init
    AuFORABackend.__init__ = init
    original_run = AuFORABackend.run
    def run(self, *a, **kw):
        nonlocal active
        active = True
        start = time.perf_counter()
        try:
            result = original_run(self, *a, **kw)
            torch.cuda.synchronize(self.sim.device)
            return result
        finally:
            stats['workload']['wall_seconds'] = time.perf_counter() - start
            active = False
    AuFORABackend.run = run
    raw = target.with_suffix('.result.json')
    sys.argv = ['run_aufora.py', *forwarded, '--report', str(raw)]
    runpy.run_path(str(REPO / 'scripts/run_aufora.py'), run_name='__main__')
    backend = holder['backend']
    nl = backend.plan.nl
    report = dict(poll_ns=args.poll_ns, legacy_sram=args.legacy_sram,
                  sram_grid=args.sram_grid, sram_block=args.sram_block,
                  workload=json.loads(raw.read_text()),
                  phases=dict(stats), advance_cycles_histogram=dict(steps),
                  reads=[dict(bus=k[0], address=k[1], length=k[2], count=v) for k, v in reads.items()],
                  graph_cache_entries=len(backend.session.cache), gpu_load_before=load_before,
                  memory_cells=len(nl.memories), logic_layers=len(backend.plan.layers),
                  sram_read_launches_per_cycle=(sum(m.rd_ports > 0 for m in nl.memories)
                                                if args.legacy_sram else 0),
                  sram_write_launches_per_cycle=(sum(m.wr_ports > 0 for m in nl.memories)
                                                 if args.legacy_sram else 0),
                  sram_sample_write_launches_per_cycle=int(bool(nl.memories) and not args.legacy_sram),
                  sram_commit_launches_per_cycle=(len(nl.memories) if args.legacy_sram
                                                  else int(bool(nl.memories))),
                  read_work_items_per_cell=Counter(backend.batch*m.rd_ports*m.width for m in nl.memories),
                  write_work_items_per_cell=Counter(backend.batch*m.word_bytes for m in nl.memories),
                  status_addresses=[m.device.reg_exe_done_0 for r in backend.runtimes for m in r._device_managers],
                  note='Completion-check wall time includes queued GPU work. Nested timings overlap. '
                       'Microbenchmarks replay post-workload state and are not application latency. '
                       'External GPU load is uncontrolled.')
    if not args.skip_micro:
        report['microbench'] = microbench(backend, args.sample_cycles, target.with_suffix('.trace.json'))
    report['gpu_load_after'] = gpu_load()
    target.write_text(json.dumps(report, indent=2) + '\n')
    print('Profile written to', target, flush=True)


if __name__ == '__main__':
    main()
