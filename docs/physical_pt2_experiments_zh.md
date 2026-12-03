# PT2 Physical Placement DP 实验设计

> 本文记录 XPU 2.6.6 私有 adapter 的历史实验。2.7.0 公共 placed-block API
> 的当前结果与能力边界见 `xpu_2_7_migration_zh.md`，本文数值不可直接沿用。

## 目标

验证以下闭环：

```text
PT2
  -> XPU kernel partition
  -> 当前持久 input inventory
  -> XPU kernel-local delivery/mapping/scheduling
  -> 多个 output physical placements 与 cost
  -> 跨 kernel DP
```

实验不要求 optimizer 实现 SUMMA、staging 或 collective，这些由 XPU 负责。

## 环境

```text
Python 3.12
Torch 2.14.1+cpu
XPU 2.6.6 / 2a6d3a74
virtualenv: .venv-pt2
```

运行：

```bash
.venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
  artifacts/tiny_linear_chain.pt2 \
  --placement-set full
```

## 实验 0：链路正确性

模型：

```text
Linear -> SiLU -> Linear
```

检查：

- PT2 被切为 3 个 kernel；
- 输入从 DRAM 开始；
- 中间输出可以保留在 all-core RSRAM；
- 最终输出满足 DRAM 约束；
- 每个 decision 带 XPU evidence digest；
- physical DP 能保留局部较慢但全局更优的中间状态。

当前已测结果：

```text
Linear: 261 ns -> all-core RSRAM
SiLU:     3 ns -> all-core RSRAM
Linear: 167 ns -> DRAM
total:   431 ns
```

## 实验 1：Placement Domain 消融

分别运行：

```bash
--placement-set dram-only
--placement-set core0
--placement-set distributed
--placement-set full
```

含义：

```text
dram-only   只允许持久 DRAM 状态
core0       允许 DRAM 与 core0 RSRAM
distributed 允许 DRAM 与 all-core RSRAM
full        使用当前声明的完整 domain
```

比较：

- total latency；
- 每层可行 output frontier；
- peak labels；
- cost query 数量；
- 最终中间 placement 路径。

预期：`distributed`/`full` 可以避免中间 tensor 写回 DRAM。

## 实验 2：Region 粒度

比较：

```text
whole PT2
per-operation kernel cuts
显式 value cuts / fused regions
```

检查切得过细是否损失：

- compute/communication overlap；
- fusion；
- shared staging；
- buffer reuse。

## 实验 3：规模增长

逐步扩大 shape 和 kernel 数量，记录：

```text
tensor domain size
cost queries
feasible output results
merged states
peak labels
wall time
XPU cache hits
```

用于确定何时需要 lazy domain、beam 或 lower-bound 剪枝。

## 当前限制

当前 adapter 只编码：

```text
DRAM replicated
core0 RSRAM replicated
row/col 共同线性切 axis-0 的 all-core RSRAM
```

因此第一轮实验只验证上述 placement 子集。row-only、col-only、二维不同轴、
partial 和 retained conversion 应在后续实验单独加入，不能把不可表达候选当作
零成本路径。
