# 本目录的共用仿真环境

原生 cocotb/Verilator 和 CUDA LUT 的全部代码、脚本、环境与缓存均在
`AuFORA/cocotb-sim`。`.venv` 是本目录内的真实环境目录，不是外部链接。

```text
cocotb-sim/
├── .venv/
├── requirements.txt           # 原生 Python 依赖
├── pyproject.toml             # 可选 CUDA LUT 包及测试配置
├── src/cuda_lut/              # CUDA LUT/SRAM、AXI 和调度器
├── scripts/
│   ├── setup_env.sh           # 原生安装；--cuda 添加 GPU 依赖
│   ├── setup_yosys.sh
│   ├── run_benchmark.py       # 通用启动入口
│   ├── run_aufora.py
│   ├── compare_verilator.py
│   └── profile_aufora.py
├── tests/
├── docs/
├── oss-cad-suite/
├── circuits/
├── server/
├── workspace/
├── build/                     # 模型、CUDA 库和报告
└── sim_build*/
```

原生环境：

```bash
make setup-env
source .venv/bin/activate
make -j8 SIM=verilator
```

在同一个环境添加并运行 CUDA LUT：

```bash
make setup-cuda-lut
make setup-yosys              # 首次综合需要可用的 Yosys
source .venv/bin/activate
make cuda-lut JOBS=10
```

已有依赖和有效模型缓存会复用。Yosys 的完整下载命令见 [README](README.md)。
CUDA 首次运行按需自动综合；原生 Verilator 直接编译 RTL。
源码位置和输出目录都按本目录解析，不依赖同级独立项目。

若把 OSS CAD Suite 的 bin 加入 PATH，应随后激活 `.venv`，确保 Python 和
cocotb 工具优先使用本地环境。`YOSYS` 和 `CUDA_HOME` 可指定系统工具位置。

## 备用源码

工作区根目录的 [tensorlut4cgra](../../tensorlut4cgra/README.md) 只用于备份历史
TensorLUT/TensorCore 源码、研究记录和当前 CUDA LUT 快照。日常运行仍全部在
本目录完成，不从备份目录导入代码或跳转执行。
