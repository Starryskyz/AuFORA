"""
Copyright (c) 2025 CGRA
All rights reserved.

This module contains a cocotb testbench for running a CGRA kernel with pytest

"""

###########
## Import from cocotb
###########
import os
import logging
import numpy as np
import itertools
import logging
import random

import cocotb

# from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb.regression import TestFactory
from cocotb.utils import get_sim_time

# from cocotbext.axi import AxiBus, AxiMaster, AxiLiteBus, AxiLiteMaster, AxiRam

## set path for  cgra_test_pylib
from test_runif import (
    DeviceInfo,
    DeviceData,
    DeviceConfig,
    DeviceStream,
    DeviceRuntime,
    Axi4LiteTb,
)
import test_runif

## ================================
## Import from kernel function py
## ================================
# @zwzhong
# from IntVecAdd import IntVecAdd
from gemm import gemm

# Use the compiler-generated drivers directly from benchmark/<name>/.
import sys
from pathlib import Path
for name in ("fir", "conv", "jacobi2d", "mvt"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark" / name))
from fir import fir
from conv import conv
from jacobi2d import jacobi2d
from mvt import mvt


tests_dir = os.path.dirname(__file__)


# ==============================
# Main cocotb coroutine
# ==============================
# def random_init_i16(shape, low=0, high=30):
#     return np.random.randint(low, high + 1, size=shape, dtype=np.int16)


# def zero_init_i16(shape):
#     return np.zeros(shape, dtype=np.int16)


def ri32(shape, low=0, high=1000):
    return np.random.randint(low, high + 1, size=shape, dtype=np.int32)


def zi32(shape):
    return np.zeros(shape, dtype=np.int32)

# ==============================
# Main cocotb coroutine
# ==============================
async def cgra_run_top_gemm(dut) -> None:
    """
    Run a CGRA kernel test.

    Args:
        dut: cocotb DUT object (Design Under Test).
    """
    # Reset DUT
    axibus = Axi4LiteTb(dut)
    await axibus.cycle_reset()
    axibus.log.info("[CGRA] Starting CGRA kernel test (intvecadd)")

    # set log level
    # axibus.log.setLevel(logging.WARNING)
    logging.getLogger("cocotb.test_cgra.axi").disabled = True
    logging.getLogger("cocotb.test_cgra.axil").disabled = True
    # logging.getLogger("test_runif").setLevel(logging.DEBUG)

    # Prepare test data
    x=ri32((32,32))
    y=ri32((32,32))
    o=zi32((32,32))
    oc=zi32((32,32))
    for i in range(0,32):
        for j in range(0,32):
            sum = 0 
            for k in range(0,32):
                sum += x[i][k]*y[k][j]
            o[i][j] = 3 *sum+2*o[i][j]



    base_dir = os.path.dirname(os.path.abspath(__file__))
    reg_json_path = os.path.join(base_dir, "../circuits/axilite_spec.json")
    adg_json_path = os.path.join(base_dir, "../circuits/aufora_cgra_adg.json")
    device1 = test_runif.create_device_info_factory(
        reg_json_path=reg_json_path, adg_json_path=adg_json_path
    )

    runtime = DeviceRuntime(
        dut=dut,
        axi=axibus.axi,
        axil=axibus.axil,
        axi_size=axibus.axi.write_if.max_burst_size,
    )

    runtime.add_device(device1)

    # Start kernel execution
    start_time = get_sim_time(units="ns")
    await gemm(runtime, x, y, oc)

    await runtime.synchronize_all()
    await RisingEdge(dut.clk)



    end_time = get_sim_time(units="ns")
    axibus.log.info(f"Sim time: {end_time - start_time} ns")

    for i in range(0,32):
        for j in range(0,32):
            if oc[i][j] != o[i][j]:
                print(f"Mismatch at ({i}, {j}): {oc[i][j]} != {o[i][j]}")
    assert np.array_equal(oc, o), "CGRA GEMM output differs from the reference"


async def _run_kernel(dut, kernel, *args):
    axibus = Axi4LiteTb(dut)
    await axibus.cycle_reset()
    logging.getLogger("cocotb.test_cgra.axi").disabled = True
    logging.getLogger("cocotb.test_cgra.axil").disabled = True
    base_dir = Path(__file__).resolve().parent
    device = test_runif.create_device_info_factory(
        reg_json_path=str(base_dir / "../circuits/axilite_spec.json"),
        adg_json_path=str(base_dir / "../circuits/aufora_cgra_adg.json"),
    )
    runtime = DeviceRuntime(
        dut=dut, axi=axibus.axi, axil=axibus.axil,
        axi_size=axibus.axi.write_if.max_burst_size,
    )
    runtime.add_device(device)
    start = get_sim_time(units="ns")
    await kernel(runtime, *args)
    await runtime.synchronize_all()
    await RisingEdge(dut.clk)
    axibus.log.info(f"{kernel.__name__}: {get_sim_time(units='ns') - start} ns")


async def cgra_run_top_fir(dut):
    rng = np.random.default_rng(1)
    x = rng.integers(-8, 9, 32, dtype=np.int32)
    coefficients = rng.integers(-8, 9, 32, dtype=np.int32)
    output = rng.integers(-8, 9, 32, dtype=np.int32)
    # Match fir.c: every output accumulates the same dot product.
    expected = (output.astype(np.int64) + x.astype(np.int64) @ coefficients).astype(np.int32)
    await _run_kernel(dut, fir, x, output, coefficients)
    np.testing.assert_array_equal(output, expected)


async def cgra_run_top_conv(dut):
    rng = np.random.default_rng(2)
    a = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    b = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    output = np.array([7], dtype=np.int32)
    # Match conv.c: a scalar reduction, not a sliding-window convolution.
    expected = (output.astype(np.int64) + np.sum(a.astype(np.int64) * b)).astype(np.int32)
    await _run_kernel(dut, conv, a, b, output)
    np.testing.assert_array_equal(output, expected)


async def cgra_run_top_jacobi2d(dut):
    rng = np.random.default_rng(3)
    a = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    b = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    expected = b.copy()
    # Match jacobi2d.c: one step, multiply by 5, preserve the boundary.
    expected[1:-1, 1:-1] = 5 * (
        a[1:-1, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
        + a[2:, 1:-1] + a[:-2, 1:-1]
    )
    await _run_kernel(dut, jacobi2d, a, b)
    np.testing.assert_array_equal(b, expected)


async def cgra_run_top_mvt(dut):
    rng = np.random.default_rng(4)
    a = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    x1 = rng.integers(-8, 9, 32, dtype=np.int32)
    x2 = rng.integers(-8, 9, 32, dtype=np.int32)
    y1 = rng.integers(-8, 9, 32, dtype=np.int32)
    y2 = rng.integers(-8, 9, 32, dtype=np.int32)
    expected1 = (x1.astype(np.int64) + a.astype(np.int64) @ y1).astype(np.int32)
    expected2 = (x2.astype(np.int64) + a.T.astype(np.int64) @ y2).astype(np.int32)
    await _run_kernel(dut, mvt, a, x1, x2, y1, y2)
    np.testing.assert_array_equal(x1, expected1)
    np.testing.assert_array_equal(x2, expected2)


# ==============================
# TestFactory registration
# ==============================
if cocotb.SIM_NAME:
    # Select gemm, fir, conv, jacobi2d, or mvt by changing this function.
    cgra_run_top = cgra_run_top_gemm
    factory = TestFactory(cgra_run_top)
    factory.generate_tests()
