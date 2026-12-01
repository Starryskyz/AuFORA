# 添加 CUDA LUT benchmark

工具生成的 kernel 驱动保持原样。手写文件只负责输入和校验，启动、综合、计时、
批量、顺序任务和报告由同一个运行器处理。

```text
AuFORA/
├── benchmark/
│   └── vecadd/vecadd.py      # 编译器生成的驱动，不修改
└── cocotb-sim/workspace/
    ├── gemm.py               # 保留原有 GEMM 驱动入口
    └── benchmarks/
        ├── __init__.py
        ├── gemm.py           # 当前 GEMM 的输入/校验适配
        └── vecadd.py         # 新例子的输入/校验适配
```

## 最小适配文件

假设生成的 `AuFORA/benchmark/vecadd/vecadd.py` 提供异步函数
`vecadd(runtime, a, b, out)`，处理长度 128 的 int32 向量加法。
添加 `workspace/benchmarks/vecadd.py`：

```python
import numpy as np
from vecadd import vecadd as kernel


def make_case(rng):
    a = rng.integers(0, 10, 128, dtype=np.int32)
    b = rng.integers(0, 10, 128, dtype=np.int32)
    out = np.zeros_like(a)
    expected = a + b

    def check():
        np.testing.assert_array_equal(out, expected)

    return (a, b, out), check
```

运行器会将所选例子的 `benchmark/<名字>/` 加入模块搜索路径，不需要复制生成文件。
当前已提供 `gemm`、`fir`、`conv`、`jacobi2d`、`mvt` 五个适配入口。

每个例子只提供两个入口：

- `kernel`：生成的异步函数，运行器会传入 `runtime` 和返回的参数元组。
- `make_case(rng)`：每次创建新的参数/输出数组，返回 `(参数元组, check函数)`。

长度、数据类型和参数顺序必须与生成驱动一致。`check()` 在所有设备任务同步后
执行，正确时可以不返回内容，错误时用断言。也可以返回一个包含 checksum 等信息
的字典；`passed=False` 或 `mismatches>0` 会使报告判为失败。

## 运行

从 cocotb-sim 根目录：

```bash
source .venv/bin/activate
make cuda-lut BENCHMARK=vecadd
make cuda-lut BENCHMARK=vecadd JOBS=10
make cuda-lut BENCHMARK=vecadd BATCH=32
```

同一 CGRA 换 benchmark 可复用硬件模型，不重新综合；RTL 改变时自动更新。
默认结果在 `build/vecadd_result.json`，可用
`CUDA_LUT_ARGS="--report build/my_result.json"` 覆盖。

`make cuda-lut` 仍默认 GEMM。其生成驱动 `workspace/gemm.py` 未改动，适配文件
`workspace/benchmarks/gemm.py` 保存原来的 32×32 int32 输入和 `3*(A@B)` 校验。

共享 NPZ 输入是可选高级功能：每个数组的前两维为 `(batch, jobs)`；使用时让
`make_case(rng, inputs=None)` 接收当前实例/任务的输入字典。当前 GEMM 已支持，
用于原有计时对照。旧 `scripts/run_aufora.py` 的参数和报告字段继续兼容。

`make compare-cuda-lut` 目前仍是 GEMM 的共享输入对照；其他 benchmark 需要对应
的原生 cocotb testbench。单独运行原生例子可使用 `make SIM=verilator MODULE=test_vecadd`。
