"""Matched-input cocotb timing counterpart to the CUDA LUT AuFORA runner."""
import hashlib
import json
import logging
import os
from pathlib import Path
import time
import numpy as np
import cocotb
from cocotb.utils import get_sim_time
from test_runif import Axi4LiteTb,DeviceRuntime,create_device_info_factory
from gemm import gemm


@cocotb.test()
async def matched_gemm(dut):
    setup_start=time.perf_counter()
    logging.disable(logging.INFO)
    inputs=Path(os.environ['AUFORA_BENCH_INPUTS'])
    lane=int(os.environ.get('AUFORA_BENCH_LANE','0'))
    with np.load(inputs,allow_pickle=False) as data:
        a=data['a'][lane].copy();b=data['b'][lane].copy()
    c=np.zeros_like(a)
    expected=(3*(a.astype(np.int64)@b.astype(np.int64))).astype(np.int32)
    tb=Axi4LiteTb(dut)
    await tb.cycle_reset()
    root=Path(__file__).resolve().parents[1]
    start_ns=get_sim_time(units='ns')
    execution_start=time.perf_counter()
    monotonic_start=time.monotonic()
    runtime=DeviceRuntime(dut,tb.axi,tb.axil,tb.axi.write_if.max_burst_size)
    runtime.add_device(create_device_info_factory(root/'circuits/axilite_spec.json',root/'circuits/aufora_cgra_adg.json'))
    job_seconds=[]
    for job in range(len(a)):
        job_start=time.monotonic()
        await gemm(runtime,a[job],b[job],c[job])
        job_seconds.append(time.monotonic()-job_start)
        if len(a)>1:
            print(f'Lane {lane} job {job+1}/{len(a)}: {job_seconds[-1]:.3f}s',flush=True)
    await runtime.synchronize_all()
    monotonic_end=time.monotonic()
    elapsed=time.perf_counter()-execution_start
    mismatches=int(np.count_nonzero(c!=expected))
    resources_released=all(m.tile_num_idle==m.device.tile_num and
        m.cfg_spm_idle==m.device.config_end_address-m.device.config_start_address for m in runtime._device_managers)
    report=dict(backend=os.environ.get('SIM','cocotb'),lane=lane,
        setup_seconds=execution_start-setup_start,simulation_seconds=elapsed,
        execution_start_monotonic=monotonic_start,execution_end_monotonic=monotonic_end,
        sim_time_ns=float(get_sim_time(units='ns')-start_ns),
        cycles=float(get_sim_time(units='ns')-start_ns)/2,
        input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),
        checksum=int(c.astype(np.int64).sum()),mismatches=mismatches,
        checksums=[int(v.astype(np.int64).sum()) for v in c],job_seconds=job_seconds,
        resources_released=resources_released,passed=mismatches==0 and resources_released)
    target=Path(os.environ['AUFORA_BENCH_OUTPUT']);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],report
