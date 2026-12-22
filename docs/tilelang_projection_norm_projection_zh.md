# 真实 TileLang block 接入：Projection -> Residual RMSNorm -> Projection

## 为什么选择这个 block

源 block 位于 `tilelang-samples/samples/placement_optimizer_blocks/`。它包含三个真实
TileLang launch 和两个 materialized 中间边界，能直接测试本项目的核心问题：中间 tensor
是否应写回 DRAM、留在 RSRAM，或者改变分片。相比单 kernel，它能区分 kernel-local 最优
与 block 端到端最优。

转换遵循 `tilelang-kernel-to-subop` skill。已有审计产物是：

- `manual_baseline.yaml`：原 TileLang placement、ZZ/ND layout 和 gem5 cycles；
- `naked_block.yaml`：去掉 placement 后的三个 launch 数学语义；
- `library.yaml`、`graph.yaml`、`lowering_report.yaml`：Graph Optimizer/XPU lowering。

本仓库新增的 PT2 不是从 TileLang 源码猜测得到，而是按 `naked_block.yaml` 重建计算，
同时保留源 kernel 的 BF16 rounding、`eps=1e-5` 和两个 graph output。TileLang placement
只进入 baseline，不反馈给 placement search。

## 运行

```bash
cd /home/yesimeng/tensor_placement_optimizer
.venv-pt2/bin/python examples/tilelang_projection_norm_projection.py \
  artifacts/tilelang_projection_norm_projection.pt2

.venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
  artifacts/tilelang_projection_norm_projection.pt2 \
  --placement-set dram-only \
  --output artifacts/tilelang_projection_norm_projection.dram.json
```

`dram-only` 是快速、确定的链路基线。完整 placement 搜索使用：

```bash
.venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
  artifacts/tilelang_projection_norm_projection.pt2 \
  --placement-set full \
  --output artifacts/tilelang_projection_norm_projection.full.json
```

当前 RMSNorm 和显式 BF16 rounding 会被 PT2 importer 分解成 18 个 source-operation
stage。`full` eager search
明显慢于三 stage demo。本次运行在生成结果文件前终止，没有可报告的 full winner；
需要先加入 launch-aware segmentation、beam 或 lower-bound，不能把缺失结果当作优化结论。

本次 `dram-only` 实测为 `14605 ns`：18 次 cost query 全部可行，0 infeasible，
`peak_labels=1`。这是链路/代价模型基线，不是 placement search 的最终胜者。

## Baseline 解释

生成的 `.tilelang-baseline.json` 保留原实现的 placement：activation/weight/output 在
4x4 mesh 上按两个逻辑轴 full-shard，局部格式为 ZZ；gamma replicated + ND。三个 launch
的 gem5 cycles 分别为 `18320 / 14398 / 18320`，总计 `51038 cycles`。

XPU 输出是 simulated nanoseconds，TileLang baseline 是 gem5 cycles。二者目前没有经过
同一时钟、同一 lowering 和同一计时边界校准，因此只能比较 placement 路径和可行性，
不能把两个数字直接计算 speedup。

## Placement 路径的 block 计时合同

上面的三段 cycles 是固定 `T x C` placement 的 compute-launch 求和。runner 在每次
`run_sunsim` 后将 output reassemble 为 host 数组，并在下一次调用中重新作为
`sunsim.Input` 预置；因此它**不能**用于比较发生边界 placement 改变的路径：host 预置
不计入 gem5 cycles，也不会产生设备上的 reshard/gather 代价。

这类路径必须使用 samples 仓库中的完整 device-resident block runner：

```text
tilelang-samples/samples/placement_optimizer_blocks/
  optimizer/projection_norm_projection/winner/block.py
```

它在一个 `torch_sunmmio.sm.Stream` 中提交 3 个 compute launch 和 4 个显式 transition
launch，所有中间值均为 device buffer；只有整个 block 完成后才回传最终值做 CPU reference
校验。当前环境的对应测试为：

```bash
pytest -q \
  samples/placement_optimizer_blocks/optimizer/projection_norm_projection/winner/test_block.py -s
```

这个 runner 才是 optimizer winner、手写 reshard 路径或任何不同边界 placement 的正确
gem5/device 验证入口。当前 Sunsim 单-ELF API 不能将多个独立 TileLang ELF 合并为一次
可计时提交；因此若要报告逐项 gem5 cycles，应记录每个 compute/transition launch 并只对
同一 block contract 的路径求和。
