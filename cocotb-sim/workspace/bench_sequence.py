"""Run the same five kernels with one runtime and no intermediate reset."""
import importlib
import json
import logging
import os
from pathlib import Path
import sys
import time

import cocotb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('gemm', 'fir', 'conv', 'jacobi2d', 'mvt')
sys.path[:0] = [str(ROOT/'workspace'), str(ROOT/'server'), str(ROOT/'src'),
               *(str(ROOT.parent/'benchmark'/name) for name in NAMES)]


def make_cases():
    rng = np.random.default_rng(17)
    cases = [(name, importlib.import_module(f'benchmarks.{name}')) for name in NAMES]
    cases = [(name, module.kernel, *module.make_case(rng)) for name, module in cases]
    if os.environ.get('AUFORA_SEQUENCE_INPUTS'):
        with np.load(os.environ['AUFORA_SEQUENCE_INPUTS'], allow_pickle=False) as saved:
            for name, _, arrays, _ in cases:
                for index, array in enumerate(arrays):
                    np.testing.assert_array_equal(array, saved[f'{name}_{index}'])
    return cases


def resources_released(runtime):
    return all(m.tile_num_idle == m.device.tile_num and
               m.cfg_spm_idle == m.device.config_end_address-m.device.config_start_address
               for m in runtime._device_managers)


async def run_sequence(runtime, cases):
    results = []
    started = time.monotonic()
    for name, kernel, arrays, check in cases:
        before = time.monotonic()
        await kernel(runtime, *arrays)
        await runtime.synchronize_all()
        seconds = time.monotonic()-before
        result = dict(check() or {})
        result.update(kernel=name, seconds=seconds, resources_released=resources_released(runtime))
        result['passed'] = (result.get('passed', True) and result.get('mismatches', 0) == 0
                            and result['resources_released'])
        assert result['passed'], result
        results.append(result)
        print(f'{name}: {seconds:.3f}s, checksum={result.get("checksum")}', flush=True)
    return dict(simulation_seconds=time.monotonic()-started, results=results, passed=True)


def save(report):
    target = Path(os.environ['AUFORA_SEQUENCE_OUTPUT'])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2)+'\n')


if cocotb.SIM_NAME:
    @cocotb.test()
    async def mixed_sequence(dut):
        from test_runif import Axi4LiteTb, DeviceRuntime, create_device_info_factory
        logging.disable(logging.INFO)
        started = time.monotonic()
        cases = make_cases()
        tb = Axi4LiteTb(dut)
        await tb.cycle_reset()
        runtime = DeviceRuntime(dut, tb.axi, tb.axil, tb.axi.write_if.max_burst_size)
        runtime.add_device(create_device_info_factory(
            ROOT/'circuits/axilite_spec.json', ROOT/'circuits/aufora_cgra_adg.json'))
        setup_seconds = time.monotonic()-started
        report = await run_sequence(runtime, cases)
        save(dict(backend='verilator', setup_seconds=setup_seconds, **report))


if __name__ == '__main__':
    from cuda_lut.runtime.aufora import AuFORABackend
    logging.disable(logging.INFO)
    started = time.monotonic()
    cases = make_cases()
    backend = AuFORABackend(ROOT.parent, batch=1, device='cuda:0',
                           build_dir=ROOT/'build/model', quantum=16, max_cycles=200000)
    setup_seconds = time.monotonic()-started
    reports = []

    async def workload(runtime):
        reports.append(await run_sequence(runtime, cases))

    backend.run(workload, [()])
    save(dict(backend='cuda', setup_seconds=setup_seconds,
              cycles=backend.session.scheduler.cycles, **reports[0]))
