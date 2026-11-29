# AuFORA: A Unified Full-Stack Framework for CGRA with Agile Deployment and Fast Verification

To be updated

## Hardware: AXI Plugin CGRA

以下环境用于 Scala/Chisel 硬件生成；Python 仿真统一使用下文的 `.venv`。

```bash
conda create -n aufora python=3.12
conda activate aufora
conda install -c conda-forge openjdk=8 --no-update-deps
conda install -c conda-forge sbt --no-update-deps
```

run script

```
cd AuFORA-CGRA
bash ./aufora.sh  
```

get
- `verilog/AuFORAWithAXI.v`
- `verilog/aufora-spec/axilite_spec.json`
- `verilog/aufora-spec/aufora_spec.json`
- `verilog/aufora-spec/aufora_cgra_adg.json`
- `verilog/aufora-spec/operations.json`

## MLIR-based Compiler

To be updated

## Cocotb Verification

原生 Verilator 和 CUDA LUT 仿真的全部代码、环境、脚本和缓存都在 `cocotb-sim`。

```bash
cd cocotb-sim
make setup-env
source .venv/bin/activate
make -j8 SIM=verilator

# 在同一环境启用 CUDA LUT
make setup-cuda-lut
make setup-yosys
make cuda-lut JOBS=10
```

CUDA LUT 首次运行会自动综合并缓存模型；后续复用。原生 Verilator 直接编译 RTL。
详细参数、工具下载及目录布局见 [仿真说明](cocotb-sim/README.md)。
