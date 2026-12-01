#!/usr/bin/env python3
"""Time GEMM/FIR/conv/Jacobi2D/MVT sequentially after one initialization."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'workspace'))
from bench_sequence import make_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=2)
    parser.add_argument('--verilator-threads', type=int, default=32)
    parser.add_argument('--output', type=Path, default=ROOT/'build/kernel_sequence_compare')
    args = parser.parse_args()
    if args.runs < 1 or args.verilator_threads < 1:
        parser.error('runs and verilator-threads must be positive')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    arrays = {f'{name}_{index}': array for name, _, values, _ in make_cases()
              for index, array in enumerate(values)}
    np.savez(out/'inputs.npz', **arrays)
    env = os.environ.copy()
    env.update(PATH=str(ROOT/'.venv/bin')+':'+env['PATH'],
               VIRTUAL_ENV=str(ROOT/'.venv'), PYTHONPATH=str(ROOT/'server')+':'+str(ROOT/'workspace'),
               AUFORA_SEQUENCE_INPUTS=str(out/'inputs.npz'), COCOTB_LOG_LEVEL='WARNING')
    build = f'sim_build_cuda_lut_verilator_t{args.verilator_threads}'
    started = time.monotonic()
    with (out/'verilator_build.log').open('a') as log:
        subprocess.run(['make','-j8','SIM=verilator',f'VERILATOR_THREADS={args.verilator_threads}',
                        f'SIM_BUILD={build}',f'{build}/Vtop'],
                       cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    build_seconds = time.monotonic()-started
    rows = []
    for run in range(1, args.runs+1):
        for backend in ('verilator','cuda'):
            prefix = out/f'{backend}_r{run}'
            env['AUFORA_SEQUENCE_OUTPUT'] = str(prefix.with_suffix('.json'))
            prefix.with_suffix('.json').unlink(missing_ok=True)
            if backend == 'verilator':
                command = ['make','SIM=verilator',f'VERILATOR_THREADS={args.verilator_threads}',
                           f'SIM_BUILD={build}','MODULE=bench_sequence',
                           f'COCOTB_RESULTS_FILE={prefix}.xml']
            else:
                command = [sys.executable,str(ROOT/'workspace/bench_sequence.py')]
            started = time.monotonic()
            with prefix.with_suffix('.log').open('w') as log:
                subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                               check=True,timeout=600)
            process_seconds = time.monotonic()-started
            report = json.loads(prefix.with_suffix('.json').read_text())
            assert report['passed'] and len(report['results']) == 5, report
            rows.append(dict(run=run,process_seconds=process_seconds,**report))
            print(backend,run,f'execution={report["simulation_seconds"]:.3f}s total={process_seconds:.3f}s',flush=True)
            (out/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
        native, cuda = rows[-2:]
        assert [r['checksum'] for r in native['results']] == [r['checksum'] for r in cuda['results']]
    means = {}
    for backend in ('verilator','cuda'):
        values = [r for r in rows if r['backend']==backend]
        means[backend] = dict(
            simulation_seconds=statistics.mean(r['simulation_seconds'] for r in values),
            process_seconds=statistics.mean(r['process_seconds'] for r in values),
            kernels={entry['kernel']:statistics.mean(r['results'][i]['seconds'] for r in values)
                     for i,entry in enumerate(values[0]['results'])})
    summary = dict(runs=args.runs,verilator_threads=args.verilator_threads,
                   verilator_build_seconds=build_seconds,means=means,rows=rows,
                   execution_speedup=means['verilator']['simulation_seconds']/means['cuda']['simulation_seconds'],
                   process_speedup=means['verilator']['process_seconds']/means['cuda']['process_seconds'])
    (out/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(means,indent=2),flush=True)


if __name__ == '__main__':
    main()
