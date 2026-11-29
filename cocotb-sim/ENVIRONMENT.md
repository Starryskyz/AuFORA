# 原生 cocotb 仿真环境

本目录的原生仿真可以独立安装和运行：

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
make -j8 SIM=verilator
```

`requirements.txt` 只包含 cocotb、cocotbext-axi 和 NumPy，不安装 GPU 后端。
新环境创建在 `cocotb-sim/.venv`。当前工作区的 `.venv` 是此前共用环境的链接，
可继续用于原生仿真，安装脚本会复用它，无需重新创建。

```text
cocotb-sim/
├── .venv/                    # Python 环境，可复用现有链接
├── requirements.txt
├── scripts/
│   ├── setup_env.sh          # 原生 Python 依赖
│   └── setup_yosys.sh        # 指定 OSS CAD Suite 版本
├── oss-cad-suite/            # 本地安装的工具
├── circuits/
├── server/
├── workspace/
└── sim_build*/               # 原生模拟器编译结果
```

Yosys 下载的完整 curl/tar 命令见 [README](README.md)。
`make setup-yosys` 不依赖 cocotb 或 GPU 项目。
正常 `make SIM=verilator` 直接编译 RTL；CUDA LUT 的逻辑综合由其后端自动完成。

如果把 OSS CAD Suite 的 bin 加入 PATH，之后再激活 `.venv`，可保证 Python
和 cocotb 工具优先使用本项目环境。`YOSYS` 可指定另一个 Yosys 可执行文件。
