#!/usr/bin/env python3
"""Compare matched AuFORA workloads on Verilator and the CUDA LUT backend."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aufora', default=os.environ.get('AUFORA_ROOT', str(root.parent)))
    parser.add_argument('--runs', type=int, default=2)
    parser.add_argument('--jobs', type=int, default=1,
                        help='sequential GEMM invocations per instance, without resetting')
    parser.add_argument('--batches', default='1,3')
    parser.add_argument('--backends', default='verilator,cuda')
    parser.add_argument('--cocotb-python', default=sys.executable)
    parser.add_argument('--gpu-python', default=sys.executable)
    parser.add_argument('--yosys', default=None,help='Yosys executable; default: YOSYS, project OSS CAD Suite, then PATH')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path, default=root / 'build/timing_verilator')
    parser.add_argument('--build-jobs', type=int, default=8)
    parser.add_argument('--verilator-threads', type=int, default=16,
                        help='threads per independent Verilator instance (default: 16)')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    try:
        batches = [int(v) for v in args.batches.split(',')]
    except ValueError:
        parser.error('--batches must contain positive integers')
    backends = args.backends.split(',')
    if args.runs < 1 or args.jobs < 1 or args.build_jobs < 1 or args.verilator_threads < 1 or min(batches) < 1:
        parser.error('runs, jobs, batches, build jobs and Verilator threads must be positive')
    if set(backends) - {'verilator', 'cuda'} or len(set(backends)) != len(backends):
        parser.error('--backends supports verilator,cuda only, without duplicates')
    if len(set(batches)) != len(batches):
        parser.error('--batches must not contain duplicates')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    aufora = Path(args.aufora).resolve()
    sim = aufora / 'cocotb-sim'
    native_env = os.environ.copy()
    native_env['PATH'] = str(Path(args.cocotb_python).absolute().parent) + ':' + native_env['PATH']
    native_env['PYTHONPATH'] = os.pathsep.join(map(str, (sim / 'server', sim / 'workspace')))
    result = dict(runs=args.runs, batches=batches, backends=backends, device=args.device,
                  verilator_threads=args.verilator_threads, jobs=args.jobs,
                  rows=[], builds={}, host_logical_cpus=os.cpu_count(),
                  rtl_sha256=sha256(sim / 'circuits/AuFORAWithAXI.v'))
    report_path = out / 'comparison.json'
    if args.resume and report_path.exists():
        previous = json.loads(report_path.read_text())
        if previous.get('jobs', 1) != args.jobs:
            raise ValueError('resume configuration differs: jobs')
        if previous.get('verilator_threads', 16) != args.verilator_threads:
            raise ValueError('resume configuration differs: verilator_threads')
        for key in ('runs', 'batches', 'backends', 'device', 'rtl_sha256'):
            if previous[key] != result[key]:
                raise ValueError(f'resume configuration differs: {key}')
        result = previous
    elif report_path.exists():
        parser.error('output already contains results; use --resume or a different --output')

    def save():
        report_path.write_text(json.dumps(result, indent=2) + '\n')

    for batch in batches:
        rng = np.random.default_rng(17)
        a = np.empty((batch, args.jobs, 32, 32), np.int32)
        b = np.empty_like(a)
        for lane in range(batch):
            for job in range(args.jobs):
                a[lane, job] = rng.integers(0, 10, (32, 32), dtype=np.int32)
                b[lane, job] = rng.integers(0, 10, (32, 32), dtype=np.int32)
        inputs = out / f'inputs_b{batch}.npz'
        if inputs.exists():
            with np.load(inputs, allow_pickle=False) as old:
                if not np.array_equal(old['a'], a) or not np.array_equal(old['b'], b):
                    raise ValueError(f'saved inputs differ: {inputs}')
        else:
            np.savez(inputs, a=a, b=b)

    # Complete compilation before any timed cases.
    build = 'sim_build_cuda_lut_verilator'
    if args.verilator_threads != 16:
        build += f'_t{args.verilator_threads}'
    if 'verilator' in backends:
        print('Preparing Verilator', flush=True)
        started = time.monotonic()
        existed = (sim / build / 'Vtop').exists()
        with (out / 'verilator_build.log').open('w') as log:
            proc = subprocess.run(['make', f'-j{args.build_jobs}', 'SIM=verilator',
                                   f'VERILATOR_THREADS={args.verilator_threads}',
                                   f'SIM_BUILD={build}', f'{build}/Vtop'],
                                  cwd=sim, env=native_env, stdout=log, stderr=subprocess.STDOUT)
        result['builds']['verilator'] = dict(wall_seconds=time.monotonic() - started,
                                             reused_existing_binary=existed, returncode=proc.returncode)
        save()
        if proc.returncode:
            raise RuntimeError(f'Verilator build failed: {out / "verilator_build.log"}')

    for backend in backends:
        for batch in batches:
            inputs = out / f'inputs_b{batch}.npz'
            input_hash = sha256(inputs)
            for run in range(1, args.runs + 1):
                label = f'{backend}_b{batch}_r{run}'
                if any(r['backend'] == backend and r['batch'] == batch and r['run'] == run
                       for r in result['rows']):
                    print('Reusing', label, flush=True)
                    continue
                print('Starting', label, flush=True)
                started = time.monotonic()
                if backend == 'verilator':
                    workers = []
                    reports = []
                    try:
                        for lane in range(batch):
                            prefix = out / f'{label}_lane{lane}'
                            prefix.with_suffix('.json').unlink(missing_ok=True)
                            env = native_env.copy()
                            env.update(AUFORA_BENCH_INPUTS=str(inputs),
                                       AUFORA_BENCH_OUTPUT=str(prefix.with_suffix('.json')),
                                       AUFORA_BENCH_LANE=str(lane), COCOTB_LOG_LEVEL='WARNING')
                            log = prefix.with_suffix('.log').open('w')
                            proc = subprocess.Popen(['make', 'SIM=verilator', f'SIM_BUILD={build}',
                                                     f'VERILATOR_THREADS={args.verilator_threads}',
                                                     'MODULE=bench_runtime', f'COCOTB_RESULTS_FILE={prefix}.xml'],
                                                    cwd=sim, env=env, stdout=log, stderr=subprocess.STDOUT)
                            workers.append((proc, log, prefix))
                        for proc, log, prefix in workers:
                            if proc.wait():
                                raise RuntimeError(f'{label} failed: {prefix.with_suffix(".log")}')
                            reports.append(json.loads(prefix.with_suffix('.json').read_text()))
                    finally:
                        for proc, log, prefix in workers:
                            if proc.poll() is None:
                                proc.terminate()
                                proc.wait()
                            log.close()
                    execution = max(r['execution_end_monotonic'] for r in reports) - min(
                        r['execution_start_monotonic'] for r in reports)
                    row = dict(simulation_seconds=execution,
                               setup_seconds_mean=statistics.mean(r['setup_seconds'] for r in reports),
                               cycles=[r['cycles'] for r in reports],
                               checksums=[v for r in reports for v in r['checksums']],
                               job_seconds=[r['job_seconds'] for r in reports],
                               passed=all(r['passed'] for r in reports))
                    assert all(r['input_sha256'] == input_hash for r in reports)
                else:
                    target = out / f'{label}.json'
                    env = os.environ.copy()
                    env['PYTHONPATH'] = str(root / 'src')
                    with (out / f'{label}.log').open('w') as log:
                        proc = subprocess.run([args.gpu_python, str(root / 'scripts/run_aufora.py'),
                                               '--aufora', str(aufora), '--batch', str(batch),
                                               '--jobs', str(args.jobs),
                                               '--inputs', str(inputs), '--report', str(target),
                                               '--device', args.device,
                                               *(['--yosys', args.yosys] if args.yosys else []),
                                               '--max-cycles', str(20000 * args.jobs)],
                                              cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                    if proc.returncode:
                        raise RuntimeError(f'{label} failed: {out / (label + ".log")}')
                    data = json.loads(target.read_text())
                    row = dict(simulation_seconds=data['simulation_seconds'],
                               setup_seconds_mean=data['setup_seconds'], cycles=[data['cycles']] * batch,
                               checksums=[r['checksum'] for r in data['results']],
                               job_seconds=data['job_seconds'], passed=data['passed'])
                    assert data['input_sha256'] == input_hash
                assert row['passed'], row
                row.update(backend=backend, batch=batch, run=run, input_sha256=input_hash,
                           process_wall_seconds=time.monotonic() - started,
                           start_monotonic=started, end_monotonic=time.monotonic())
                result['rows'].append(row)
                save()
                print(f"{label}: execution {row['simulation_seconds']:.3f}s; "
                      f"process wall {row['process_wall_seconds']:.3f}s", flush=True)
    for batch in batches:
        rows = [r for r in result['rows'] if r['batch'] == batch]
        assert all(r['checksums'] == rows[0]['checksums'] for r in rows)
        assert len({r['input_sha256'] for r in rows}) == 1
    result['summary'] = []
    for backend in backends:
        for batch in batches:
            rows = [r for r in result['rows'] if r['backend'] == backend and r['batch'] == batch]
            values = [r['simulation_seconds'] for r in rows]
            result['summary'].append(dict(backend=backend, batch=batch, jobs=args.jobs, samples=len(rows),
                mean_execution_seconds=statistics.mean(values), min_execution_seconds=min(values),
                max_execution_seconds=max(values),
                mean_process_wall_seconds=statistics.mean(r['process_wall_seconds'] for r in rows)))
    save()
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
