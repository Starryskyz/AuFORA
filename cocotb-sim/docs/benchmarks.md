# CUDA LUT 与 Verilator 计时

以下是本机 RTX 4090、PyTorch 2.6.0+cu124、Verilator 5.044 的迁移前历史测量，
用于保留性能背景，并非迁移后重新测得的保证值。仅列当前保留的 CUDA LUT 路径。

| 场景 | CUDA LUT 执行时间 | Verilator 执行时间 | Verilator 线程配置 |
|---|---:|---:|---|
| batch=1，单任务，两次均值 | 3.68 s | 8.68 s | 每实例 16 |
| batch=3，单任务，两次均值 | 3.75 s | 9.62 s | 每实例 16 |
| batch=32，单任务，两次均值 | 6.91 s | 9.73 s | 每实例 1 |
| batch=1，顺序 10 任务，一条序列 | 17.44 s | 86.78 s | 每实例 32 |

batch=32 的原默认 16 线程/实例配置造成严重争用，超时停止，未用作加速比基线。
所有已完成比较的逐次结果与共享输入均通过校验。顺序任务之间不复位；
CUDA 首次任务约 3.50 s，随后每次约 1.55 s。

执行时间不含初始化和进程启动；例如顺序 10 次的总进程耗时分别为 29.45 s 与
94.36 s。Verilator 编译另行记录。比较脚本不独占 GPU，短样本也不能替代严格的
性能统计；应在当前机器用 README 中的命令重新测量。

迁移前原始数据所在的 AuFORA 根目录 `build/` 已清理，上表仅保留历史测量摘要。
新测量写入 `cocotb-sim/build/`。任务执行与初始化时间应使用同一计时口径比较。

## 五种 kernel 在一次初始化后顺序运行

2026-11-30 实测，顺序为 GEMM → FIR → conv → Jacobi2D → MVT。
两端均为一个实例、一个 runtime，中途不复位，每项结束后同步、校验并检查资源释放。
使用共享 NPZ 输入；Verilator 为 32 线程，CUDA LUT 使用 RTX 4090（GPU 0）。
GEMM 沿用 `workspace/gemm.py`，其余四项直接使用 `benchmark/<名字>/` 中生成的驱动。

| 计时口径（三轮平均） | Verilator | CUDA LUT |
|---|---:|---:|
| 五项执行合计 | 33.71 s | 29.66 s |
| 含 Python 启动和一次初始化 | 43.37 s | 43.63 s |

Verilator 执行时间范围为 31.36–36.17 s，CUDA LUT 为 14.08–42.16 s。
GPU 0 同时存在其他计算进程，因此这组三轮均值不能当作独占 GPU 的稳定性能。
两端三轮共 30 次 kernel 执行均通过校验。RTL 编译和 Yosys 综合不计入上表。

复现命令：`python scripts/compare_kernel_sequence.py --runs 3 --verilator-threads 32`。
逐项耗时、原始输入和完整报告保存在 `build/kernel_sequence_compare/`。
