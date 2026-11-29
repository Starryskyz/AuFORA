# CUDA LUT 的自动综合

CUDA LUT 入口是本目录 `scripts/run_aufora.py`，由 `make cuda-lut` 调用。
它从当前 AuFORA 仓库的 `cocotb-sim/circuits/AuFORAWithAXI.v` 综合方向明确的
`AuFORAWithAXI` 顶层，不综合原生 cocotb 的 inout testbench wrapper。

## Yosys

从 cocotb-sim 安装：

```bash
make setup-yosys
```

固定 OSS CAD Suite 版本为 `2026-10-02`，完整 curl/tar 命令见 README。
工具安装在本目录 `oss-cad-suite/`。选择优先级为显式 `--yosys`、`YOSYS`、
本目录 `oss-cad-suite/bin/yosys`、PATH。显式路径错误会直接报错。

## 流程

仿真初始化时调用 `prepare_aufora_model()`：

```text
RTL/综合前端签名检查
  ├─ 缓存有效 → 加载 JSON
  └─ 缓存缺失或改变 → Yosys 综合 → 保存 JSON、日志及签名
```

主要 pass 为 read_verilog、hierarchy、proc、opt、memory -nomap -nowiden、
async2sync、techmap、dfflegalize、abc -lut 6，最后展平并 write_json。
SRAM 保留为独立存储体，不执行 memory_map 展开；普通逻辑变为最多六输入 LUT。

默认输出为本目录：

```text
build/model/AuFORAWithAXI_hybrid_hier.json
build/model/AuFORAWithAXI_hybrid_hier.log
build/model/AuFORAWithAXI_hybrid_hier.manifest.json
```

签名包括输入 RTL 和综合前端的 SHA256、顶层、LUT 宽度及层次模式。
工具版本改变时，可用 `make cuda-lut CUDA_LUT_ARGS="--rebuild"` 强制更新。
有效缓存可以不启动 Yosys；综合失败和超时会提示日志位置。

源码入口在 `src/cuda_lut/frontend/aufora.py`、`frontend/hybrid.py` 和
`frontend/tools.py`。普通 Verilator 仿真直接编译 RTL，不使用这套 JSON 模型。
