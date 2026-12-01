# Cocotb CGRA Simulator

## 快速开始

以下命令均在 **AuFORA/cocotb-sim/** 执行，使用原生 cocotb/Verilator 仿真：

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
make -j8 SIM=verilator
```

原生仿真的 Python 依赖为 `requirements.txt` 中的 cocotb、cocotbext-axi 和 NumPy。
CUDA LUT 的代码、脚本、环境和缓存也都位于本目录。
Makefile 自动加入 `server/` 和 `workspace/` 的 Python 导入路径。

## 依赖安装

### 1. Python environment

推荐使用 Python 3.12。`scripts/setup_env.sh` 优先使用 uv；没有 uv 时使用
venv/pip。已有 `.venv` 可直接激活，环境布局见 [ENVIRONMENT.md](ENVIRONMENT.md)。
CUDA LUT 首次安装用 `make setup-cuda-lut`，在同一 `.venv` 中安装 PyTorch 2.6.0+cu124
和本目录的 `cuda_lut` 包，无需另一个项目或环境。

### 2. Verilator

将 Verilator 和 C++ 编译器加入 PATH，当前工作区已验证 Verilator 5.044：

```bash
verilator --version
```

`make SIM=verilator` 直接编译 `circuits/test_cgra.v` 和
`circuits/AuFORAWithAXI.v`，不需要先运行 Yosys。
`VERILATOR_THREADS` 控制每实例线程数，默认 16，例如：

```bash
make SIM=verilator VERILATOR_THREADS=32 SIM_BUILD=sim_build_verilator32
```

改变线程数时使用独立的 `SIM_BUILD`，避免复用其他配置的二进制。

### 3. Yosys download

Yosys 供 CUDA LUT 后端自动综合使用，原生 Verilator 仿真无需此步骤。
从 **本目录**下载指定的 OSS CAD Suite：

```bash
curl -L -O https://github.com/YosysHQ/oss-cad-suite-build/releases/download/2026-10-02/oss-cad-suite-linux-x64-20261002.tgz

mkdir -p oss-cad-suite

tar -xf oss-cad-suite-linux-x64-20261002.tgz \
    -C oss-cad-suite \
    --strip-components=1

export PATH="$PWD/oss-cad-suite/bin:$PATH"
yosys -V
```

也可用 `bash scripts/setup_yosys.sh` 或 `make setup-yosys` 安装同一版本。
安装位置为本目录 `oss-cad-suite/`；脚本将压缩包缓存到 `build/downloads/`。
该发行包适用于 Linux x86_64，包含 Yosys/ABC。已有安装通过 `YOSYS` 指定。

## CUDA LUT 仿真

所有命令都在当前 `cocotb-sim` 目录运行：

```bash
# 首次安装 GPU 依赖；已经安装过可跳过
make setup-cuda-lut
source .venv/bin/activate

make cuda-lut                       # 单实例、一次任务
make cuda-lut BATCH=1 JOBS=10        # 同一实例顺序执行十次，输入不同
make cuda-lut BATCH=32 JOBS=1        # 三十二个独立实例

# 其他 C benchmark，直接使用 ../benchmark/ 下编译生成的驱动
make cuda-lut BENCHMARK=fir
make cuda-lut BENCHMARK=conv
make cuda-lut BENCHMARK=jacobi2d
make cuda-lut BENCHMARK=mvt
# 同样支持批量和顺序任务
make cuda-lut BENCHMARK=jacobi2d BATCH=2 JOBS=2
```

入口统一运行本目录 `scripts/run_benchmark.py`，默认 `BENCHMARK=gemm`，源码为
`src/cuda_lut/`。原 `scripts/run_aufora.py` 保留为兼容入口。
`BATCH` 是独立实例数，`JOBS` 是每实例任务数；任务之间不复位。
`CONCURRENT=1` 可用多个 stream 竞争同一实例。

首次运行、模型缓存缺失或 RTL/综合前端改变时，自动调用 Yosys 综合
`circuits/AuFORAWithAXI.v`；已有有效缓存则直接加载。
本目录 `oss-cad-suite/bin/yosys` 会自动识别，也可设置 `YOSYS` 或通过
`CUDA_LUT_ARGS="--yosys /path/to/yosys"` 指定。

模型、综合日志和签名写入 `build/model/`；CUDA 库缓存为 `build/cuda/`。
默认结果为 `build/<BENCHMARK>_result.json`，例如 `build/jacobi2d_result.json`。
四个新例子与 Verilator 使用同一份生成驱动，输入和结果校验在
`workspace/benchmarks/<名字>.py` 中；Jacobi2D 同时校验边界，MVT 校验两个输出。
需要强制重综合时：

```bash
make cuda-lut CUDA_LUT_ARGS="--rebuild"
```

该步骤保留 SRAM，只把普通逻辑映射为 CUDA LUT。原生 `make SIM=verilator`
直接编译 RTL，不经过这一步。详细流程见 [综合说明](docs/synthesis.md)。

新例子只需增加一个十几行的适配文件，再运行 `make cuda-lut BENCHMARK=名字`，
无需修改核心或复制启动脚本。详见 [添加 benchmark](docs/adding_benchmark.md)。

## 比较与测试

```bash
make compare-cuda-lut COMPARE_ARGS="--runs 1 --batches 1 --jobs 10 --verilator-threads 32 --output build/timing_seq10"
python -m pytest -q
python -m pytest -q -m integration
python scripts/profile_aufora.py --batch 1 --profile-output build/profiling/cuda.json
```

CUDA 测试与比较需先安装 `make setup-cuda-lut`。比较仅包含 Verilator 和 CUDA LUT，
使用相同输入并校验每次输出，分别记录执行时间和含启动/初始化的总耗时。
非默认线程数用独立 Verilator 编译目录。测试只覆盖实际 CGRA SRAM、运行时和 GEMM。
架构与计时口径见 [架构说明](docs/architecture.md)、[计时说明](docs/benchmarks.md)。

比较五种 kernel 在同一次初始化后的顺序执行：

```bash
python scripts/compare_kernel_sequence.py --runs 2 --verilator-threads 32
```

顺序为 GEMM → FIR → conv → Jacobi2D → MVT。每端只创建一次 runtime，kernel 之间不复位，
每项执行后同步并校验。输入共享文件、逐项耗时和两轮平均结果保存在
`build/kernel_sequence_compare/`；RTL 编译时间与执行计时分开记录。

## 原生 server 与 C++ API

### 运行server与C++ API示例（C++）

将`Makefile`中修改为`MODULE = $(SERVER)`

```bash
source .venv/bin/activate
make
```

已启动server,切换至另一终端

```bash
g++ -o test workspace/test.cpp client/*.cpp -I client
./test
```

关闭`server`，可使用
```bash
# 关闭server端口
fuser -k 8888/tcp

# 或者手动找到后台进程
ps aux | grep cocotb
kill -9 <PID>
```

## 仿真tb编写说明

注意切换硬件时请同步修改circuits目录下的所有硬件描述。

### 基本概念

- 异步编程
- stream流与并发
- AXI协议
- CGRA执行逻辑
  - 传输配置信息，`apply`
  - 加载配置信息，`config`
  - 传输数据，`memcpyH2D`（Host to Device主机到设备）
  - 启动阵列，`execution_start`
  - 等待阵列运算结束，`memcpyFence`，（可以不用，自动判断结束）
  - 取回结果，`memcpyD2H`


### 在Python中仿真

详细讲述了python中的tb编写方式。

直接读代码更快。

1. 获取硬件描述
    ```python
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # 阵列信息
        reg_json_path = os.path.join(base_dir, "../circuits/axilite_spec.json")
        adg_json_path = os.path.join(base_dir, "../circuits/vitra_cgra_adg.json")
        # 创建设备描述符
        device1 = test_runif.create_device_info_factory(
            reg_json_path=reg_json_path, adg_json_path=adg_json_path
        )
    ```

2. 加载运行时
    ```python
        axibus = Axi4LiteTb(dut)
        await axibus.cycle_reset()

        runtime = DeviceRuntime(
            dut=dut,
            axi=axibus.axi,
            axil=axibus.axil,
            axi_size=axibus.axi.write_if.max_burst_size,
        )

        runtime.add_device(device1)
    ```

3. 准备测试数据
    ```python
        cfgbit_IntVecAdd = [0x9000, 0x4000, 0x0008, ...]
        a = np.random.randint(0, 10, size=(20), dtype=np.int16)
        b = np.random.randint(0, 10, size=(20), dtype=np.int16)
        c = np.zeros(shape=(20), dtype=np.int16)

        a_ptr = DeviceData(0x0, 40)
        b_ptr = DeviceData(0x2000, 40)
        c_ptr = DeviceData(0x4000, 40)

        config_IntVecAdd = DeviceConfig(
            config_values=cfgbit_IntVecAdd, iob_en=[0x07], tile_en=[0x01], data_ptr=[a_ptr, b_ptr, c_ptr]
        )
    ```


4. 递交任务
    ```python
        # 注意，await是异步编程必须，执行顺序与任务递交顺序一致，但非阻塞直接返回

        stream = runtime.create_stream()

        # 申请运算所需资源（锁定并独占）
        await stream.apply(config_IntVecAdd)
        await stream.config(config_id=0)
            
        # 传输数据(内部调用AXI)
        await stream.memcpyHostToDevice(d_data=a_ptr, h_data=a, size=len(a))
        await stream.memcpyHostToDevice(d_data=b_ptr, h_data=b, size=len(b))
        
        await stream.execution_start()
    
        await stream.memcpyDeviceToHost(d_data=c_ptr, h_data=c, size=len(c))


        # 在此步后强制同步，拿到仿真结果
        await stream.synchronize()
        
        # 清理资源
        await runtime.destory_stream(stream)

    ```

#### 对于Python的补充

编译器已经支持一键生成`4. 递交任务`中的逻辑，用户只需准备数据及检查返回结果即可。

想了解`runtime`内部的具体工作逻辑可以找`zwzhong`。

### 在C++中仿真

实际操作是使用TCP/IP协议进行了进程间通信（暂时未改用UDP）。

1. 使用`api_stream.h`，则逻辑与python中完全一致。

2. 使用`api_axi.h`，则化简到只有4条命令。
   1. void sendConfig();
   2. void enableArray();
   3. void sendData();
   4. void fetchData();


