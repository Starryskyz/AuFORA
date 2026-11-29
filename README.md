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

原生 cocotb/Verilator 的环境、脚本和说明位于 `cocotb-sim`。

```bash
cd cocotb-sim
bash scripts/setup_env.sh
source .venv/bin/activate
make -j8 SIM=verilator
```

需要 CUDA LUT 自动综合时，可在同一目录安装 Yosys：

```bash
make setup-yosys
```

原生 Verilator 仿真直接编译 RTL；CUDA LUT 由后端按需自动综合。
具体安装命令和环境布局见 [仿真说明](cocotb-sim/README.md)。
