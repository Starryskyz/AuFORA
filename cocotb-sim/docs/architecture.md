# CUDA LUT CGRA 仿真

编译前端通过 Yosys 保留同步 `$mem_v2`，普通逻辑映射为最多六输入 LUT 和触发器。
每层 LUT 用普通 CUDA 线程读取输入位、形成索引，再从 64-bit 真值表移位取值。
层间使用内核边界保证依赖顺序，CUDA graph 复用推进步骤。

SRAM 使用 `(batch, depth, ceil(width/8))` 的字节存储，独立于 Boolean 信号缓冲区。
一个 block 独占一个 SRAM/批次实例，先采样读结果，再经同步执行掩码写入；
所有 SRAM 访问完成后，再统一提交读输出，避免跨 SRAM 的同边沿新状态泄漏。
当前 CGRA 的 208 个 SRAM 字节平面每周期共用两个内核，替代原先 624 次启动。

支持同步正边沿端口、逐位写使能、读使能与保持、同步读输出复位、写优先级及
read-first/write-through 掩码。初始化和未定义冲突选择二态零值；越界写忽略，
越界读为零。异步端口、多时钟等未支持情形由前端拒绝。
`NumpyHybridSim` 为验证参考，正式 GPU 仿真只有 CUDA LUT 路径。

`AuFORABackend` 从指定硬件仓库载入 DeviceRuntime 和生成的 GEMM，
`SimulationSession` 将定时器、队列、事件绑定到周期调度器；原生 cocotb 未绑定时
仍使用原 cocotb 调度。GPU 侧总线状态机驱动 AXI/AXI-Lite，包含真实配置、数据传输、
完成轮询和读回，并非直接调用数学矩阵乘法替代 CGRA 执行。

模型和 CUDA 库缓存归本目录 `build/` 所有。缓存签名包含输入 RTL/前端源码与 CUDA
编译选项。RTL、生成 kernel、原生 cocotb、客户端和测试平台均在当前 cocotb-sim 目录。

完整 CGRA 的下载、独立综合入口与 pass 流程见 [综合说明](synthesis.md)。
