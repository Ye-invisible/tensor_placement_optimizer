# 真实 Workload 与 TileLang 实验矩阵

## 目标

真实 workload 实验负责证明问题具有实际来源、输入语义正确、搜索行为能覆盖分支、
多输出和长链。当前阶段不依赖 XPU 性能接口。性能结论等 XPU 公共 API 补齐后再运行。

机器可读清单位于
`examples/real_workload_experiment_matrix.yaml`，可用以下命令检查所有 PT2 和基线
资产是否齐全，并记录文件摘要。

```bash
.venv-pt2/bin/python scripts/check_real_workload_matrix.py \
  --output /tmp/real-workload-inventory.json
```

当前矩阵包含四个 workload、20 个确定性 seed 和 5 种搜索模式，共计划 400 个算法运行。

## 两条当前证据链

### 语义与来源

运行 PT2 export、reload 和 eager 对照。

```bash
.venv-pt2/bin/python -m unittest \
  tests.test_real_block_pt2_exports \
  tests.test_tilelang_projection_norm_projection -v
```

四个 workload 分别覆盖三段 FFN、旁路双输出、投影三输出和三个真实 TileLang launch。
Projection/Norm/Projection 另有人工审计的 TileLang baseline，三个 launch 合计
`51038 gem5 cycles`。

### 算法

每个 PT2 在 mimic 上运行 exact、beam-1、beam-4、beam-8 和 beam-16。exact 模式在可
穷举 case 上必须与独立 exhaustive oracle 完全一致。beam 只报告近似结果。

每次运行至少保存总时延、query 数、peak labels、merged states、上界剪枝数和 wall
time。20 个 seed 用于覆盖 cost 与 custody 变化，不能将 seed 当成不同硬件测量。

## Paper 表格

第一张表报告 workload 结构。

| Workload | Kernel/Stage 特征 | Graph outputs | 主要验证内容 |
|---|---|---:|---|
| MiniMax Dense FFN | projection/activation/projection | 1 | 长链和晚使用权重 |
| Residual + RMSNorm | branch + reduction | 2 | liveness 和最终约束 |
| MLA Q/KV-A | projection + typed split | 3 | 多输出 frontier |
| Projection/Norm/Projection | 3 TileLang launches | 2 | 真实来源和 audited baseline |

第二张表报告算法正确性。每行给 exact 与 exhaustive 是否一致、20 seed 通过数和失败数。

第三张表报告搜索消融。每个 beam width 给出相对 exact 的 objective ratio、query
reduction、peak-label reduction 和 wall-time reduction。

建议两张图。

1. x 轴为 beam width，左 y 轴为 objective ratio，右 y 轴为 query count。
2. x 轴为 stage 数或 workload，堆叠显示 expanded、merged、bound-pruned labels。

## TileLang 结果口径

TileLang baseline 是 gem5 cycles，mimic 是合成代价，未来 XPU 输出是 simulated ns。
三者分别回答来源正确性、算法正确性和设备性能问题。当前不能跨口径计算 speedup。

性能阶段需要同一 lowering、同一硬件配置和同一计时边界。满足这些条件后，才比较
DRAM-only、local greedy、uniform placement、beam 和 exact DP。

## 当前缺口

- TileLang 三个 launch 尚未在 PT2 中保持为三个 launch-aware segment。
- RMSNorm 的细粒度 PT2 分解会产生 18 个 stage，完整搜索规模过大。
- mimic 需要批量 runner 汇总 20 seed 与 5 种搜索模式。
- XPU 矩阵分片、SUMMA 和 terminal custody 补齐后才能生成性能表。

因此近期的完成标准是语义测试通过、mimic exact 与 exhaustive 一致、beam 消融可重复。
XPU 性能不作为这两个里程碑的阻塞项。
