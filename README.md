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

### Polygeist / cgeist

先编译 Polygeist 配套的 LLVM/MLIR 18，再编译提供 C → MLIR 前端的 `cgeist`。
需要 C/C++ 编译器、CMake 3.20+、Ninja 和 Python 3。以下命令均在 AuFORA 仓库根目录执行。

```bash
git clone https://github.com/llvm/Polygeist.git
# 固定到 LinGo 当前使用的 Polygeist 版本；LLVM 子模块随之固定。
git -C Polygeist checkout 9179e8e6e42d70ac253a3f02e458e4675cbea4c3
git -C Polygeist submodule update --init --recursive --progress
```

先构建 LLVM、MLIR 和 Clang：

```bash
cmake -G Ninja \
  -S Polygeist/llvm-project/llvm \
  -B Polygeist/llvm-project/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_DUMP=ON \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=ON \
  -DLLVM_ENABLE_LIBEDIT=OFF \
  -DLLVM_TARGETS_TO_BUILD=X86 \
  -DLLVM_ENABLE_PROJECTS="clang;mlir" \
  -DCMAKE_INSTALL_PREFIX="$PWD/Polygeist/llvm-project/install"

ninja -C Polygeist/llvm-project/build -j16
ninja -C Polygeist/llvm-project/build install
```

再使用同一套 LLVM/MLIR 构建 Polygeist：

```bash
cmake -G Ninja \
  -S Polygeist \
  -B Polygeist/build \
  -DMLIR_DIR="$PWD/Polygeist/llvm-project/build/lib/cmake/mlir" \
  -DCLANG_DIR="$PWD/Polygeist/llvm-project/build/lib/cmake/clang" \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DCMAKE_BUILD_TYPE=Debug

ninja -C Polygeist/build -j16

export PATH="$PWD/Polygeist/build/bin:$PWD/Polygeist/llvm-project/build/bin:$PATH"
cgeist --version
mlir-opt --version
```

`cgeist` 位于 `Polygeist/build/bin/cgeist`，配套的 `mlir-opt` 位于
`Polygeist/llvm-project/build/bin/mlir-opt`。生成供 ADORA 使用的循环 IR 时，
给 `cgeist` 添加 `--raise-scf-to-affine --memref-fullrank`。
当前 ADORA 的入口使用 `adora-compiler/tools/adoracc/adoracc.py`，其中已有模块元数据清理，
用于处理 Polygeist 输出与现有 ADORA 之间的 DLTI 版本差异。

### ADORA 构建

`adora-compiler` 提供 `cgra-opt`（循环优化与 CDFG 生成）、`tensor-opt`（张量优化）
和 `cgra-mapper`（CGRA 映射与调用代码生成）。C kernel 流程只需要 Polygeist 和 ADORA，
无需构建可选的 ONNX / torch-mlir 前端，也无需安装 Chipyard。

**工具链选择：**当前 ADORA 源码及已有构建使用 ONNX-MLIR 配套的 LLVM/MLIR 20，
上面的 Polygeist 使用 LLVM/MLIR 18。两者通过文本 MLIR 衔接；
不能直接将 Polygeist 的 LLVM 18 路径用于重编译当前未经移植的 ADORA。
ADORA 原 README 中的 LLVM 18 说明与当前源码接口存在差异。

以下仍在 AuFORA 根目录执行。`ADORA_LLVM_ROOT` 使用当前机器已有的兼容工具链，
其他机器需替换为对应的 LLVM/MLIR **构建目录**；四个 LLVM/MLIR 路径必须指向同一套工具链。

```bash
export ADORA_LLVM_ROOT=/home/share/onnx-mlir/third_party/llvm-project-onnx/build

cmake -G Ninja \
  -S adora-compiler \
  -B adora-compiler/build \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_INSTALL_PREFIX="$PWD/adora-compiler/build" \
  -DMLIR_DIR="$ADORA_LLVM_ROOT/lib/cmake/mlir" \
  -DLLVM_DIR="$ADORA_LLVM_ROOT/lib/cmake/llvm" \
  -DLLVM_BUILD_DIR="$ADORA_LLVM_ROOT" \
  -DLLVM_INSTALL_DIR="$ADORA_LLVM_ROOT" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

cmake --build adora-compiler/build -j16 \
  --target cgra-opt tensor-opt cgra-mapper adoracc.py

export PATH="$PWD/adora-compiler/build/bin:$PATH"
export GeneralOpNameFile="$PWD/adora-compiler/lib/DFG/Documents/GeneralOpName.txt"
cgra-opt --help
cgra-mapper --help
```

产物位于 `adora-compiler/build/bin/`，可直接使用，无需先安装。
可选安装与回归测试命令：

```bash
cmake --build adora-compiler/build -j16 --target install
cmake --build adora-compiler/build -j8 --target check-adora
```

原 `adora-compiler/build_adora.sh` 也可用于构建，但需先核对其中的工具链路径；
它仅在构建目录不存在时运行 CMake。更换工具链时应另建构建目录并显式配置。

### C kernel 编译与映射

将自己的 C 源文件作为 `kernel.c`，先显式生成 affine MLIR，再交给 `adoracc.py`：

```bash
mkdir -p build/kernel
cgeist kernel.c -O2 -S --raise-scf-to-affine --memref-fullrank \
  -o build/kernel/kernel.mlir

adoracc.py build/kernel/kernel.mlir \
  --work-dir build/kernel \
  -o build/kernel/kernel_opt.mlir
```

优化后的 MLIR 为 `build/kernel/kernel_opt.mlir`；中间 IR 与 CDFG 位于
`build/kernel/adora-cc-ir/` 下的 `0_kernels/`、`1_kernels_opt/`、`2_dfgs/` 和 `tempfiles/`。

块搬运允许包含冗余数据：扩展到整行的维度从第 0 列搬入，IOB 按原有计算偏移和
循环范围访问有效元素。cocotb 调用代码将带冗余区域的输出块原始内容预载到单独分配的
输出缓冲区，再计算并整体回读，以保留未更新的边界；计算输入、输出的 bank 分配策略不变。
例如 Jacobi2D 搬运 `30×32` 的完整行块，仅更新其中 `30×30` 个点。

使用上文硬件生成的 AuFORA 架构文件，生成 cocotb 调用代码：

```bash
cgra-mapper build/kernel/kernel_opt.mlir \
  --adg=AuFORA-CGRA/verilog/aufora-spec/aufora_cgra_adg.json \
  --op-file=AuFORA-CGRA/verilog/aufora-spec/operations.json \
  --output-type=pytest \
  --output=build/kernel/kernel.py
```

SDK 调用代码使用 `--output-type=sdk` 并将输出文件改为 `.c`。
完整选项见 [ADORA 使用指南](adora-compiler/build_tools/C_Compiler_instruction.md)，
可选 ONNX 前端的构建见 [ADORA README](adora-compiler/README.md#3-adora-onnx-mlir-optional)。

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
