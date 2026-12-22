# M=512 张量放置 gem5 验证说明书

## 目标与结论边界

目标是在同一 BF16 `GEMM -> SiLU -> ReLU` device-resident block 下，用 gem5 比较：

1. core0：完整 X/W/Y，仅 core 0 计算；
2. EE：`x=row_shard(M)`、`W=col_shard(N)`、`Y=full_shard(M,N)`；
3. optimizer winner：`x=mesh_as_line(M)` 的 16-way M-shard、`W=replicated`、中间及输出保持 `mesh_as_line(M)`。

形状固定为 `M=512, K=128, N=128`，mesh 为 `4x4`。三条路径必须共用输入、BF16 舍入边界、CPU 参考和最终输出 ABI。gem5 cycles 与 XPU simulated-ns 分开报告，不能相互换算。

截至本说明书生成时，**单 kernel gem5 链路已数值通过**，但完整三 launch block 尚未数值通过；因此不得报告三条完整路径的 gem5 cycles 相对关系。

## 运行环境

容器：`general-dev-yesimeng`；样例根目录：`/workspace/tilelang-samples`。

启动前必须设置：

```bash
cd /workspace/tilelang-samples
source build/env.sh
export PATH=/usr/bin:$PATH
export CMAKE_PREFIX_PATH=/opt/sunmmio/sudeck:/opt/sunmmio/sutensor-proto:/opt/sunmmio
export PYTHONPATH=/workspace/tilelang-samples/third_party/Tilelang:/workspace/tilelang-samples:$PYTHONPATH
/workspace/tilelang-samples/.venv/bin/python -c 'import torch, tilelang, sunsim; print(torch.__version__)'
```

这四项均必要：

- `build/env.sh` 提供 toolchain、gem5 与 runtime 基础路径；
- `/usr/bin/cmake` 避开 venv 中缺失 `CMAKE_ROOT` 的 CMake；
- `sutensor-proto` 前缀使 SuDeck launcher 能找到 `SuTensorProtoConfig.cmake`；
- 显式 samples venv 保证 `torch`、`ml_dtypes` 与 `sunsim` ABI 一致；
- 显式 TileLang 源树使已构建的 editable 开发库可导入。

## 已通过的 gem5 验证

运行：

```bash
/workspace/tilelang-samples/.venv/bin/python -m pytest -q -s \
  samples/placement_optimizer_blocks/test_xpu_supported_kernel_gem5.py
```

本轮通过（`1 passed`），并输出：

| 单 kernel | gem5 cycles |
|---|---:|
| EE all-core GEMM | 6406 |
| II K-shard-grid GEMM | 7819 |
| replicated-input GEMM | 15388 |
| all-core full-shard add | 6300 |
| all-core full-shard SiLU | 6250 |

这些数值仅验证 TileLang 编译、SuDeck launcher、gem5、all-core GEMM/pointwise placement
和数值检查的链路；它们不是 M=512 三路径 block 的总时延。

## 当前完整 block 阻塞

既有 `test_supported_matmul_chain_gem5.py` 能完成多个 launch，但在 EE 路径的最终 `out.cpu()`
readback 中出现少量未初始化量级数据，未通过 CPU BF16 参考。单 kernel 测试已通过，因此应优先
检查跨 launch device buffer 的 placement/custody、stream synchronization 与 final reassembly，
而不是采纳该次 cycles。

此外，XPU optimizer winner 的 placement 是 `mesh_as_line(0)`，不是既有 EE 样例的二维
`full_shard(0, 1)`。后者将 M 与 K 分别绑定到二维 mesh，不能替代 16-way M-shard winner。

## 正确的三路径 runner 要求

专用 runner 位于
`tensor_placement_optimizer/scripts/run_gem5_m512_placement_compare.py`。在它能作为正式实验
runner 前，必须满足：

1. core0 kernel 使用 TileLang 当前版本支持的嵌套 `T.serial`，而非不支持的 `T.Grid`；
2. `mesh_as_line(0)` kernel 的 MeshTensor local shape 与 TileLang ABI 一致，M=512 时为每核
   `32x128` activation/output；
3. 三个 launch 在同一 device stream，intermediate 是 device buffer，不经 host reassembly；
4. 每一路只最终同步一次，并对最终 BF16 输出做 CPU reference comparison；
5. 每个 launch 的 receipt cycles 以及三者总 cycles 都写入单独 JSON；
6. 任一路数值失败或 gem5 非零退出时，整条路径标记 failed，禁止作为相对性能结论。

完成上述条件后，运行 core0、EE 和 mesh-line 三条路径，并只比较同一 block contract 的总 gem5
cycles。XPU 结果（core0 4067 ns、EE 417 ns、exact mesh-line 379 ns）只能作为待验证的排序
假设，不能代替 gem5 结论。
