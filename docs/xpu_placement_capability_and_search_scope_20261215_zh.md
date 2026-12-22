# ArchLab 2.7.2 XPU Placement 表达能力验收报告

验收日期：2026-12-17  
发布包：`archlab-2.7.2-py3-none-any.whl`  
稳定快照：`0800d1fd55406f73c26b6a4000e2e6f20f457bca`  
发布来源：`ecad5e7fe0cb9881be437bdca89f4f11d8e584d2`  
硬件：A4E，4×4 all-core mesh

## 结论

ArchLab 2.7.2 的 public placed-block API 已实测支持：core0 完整 pointwise block、固定
full-K all-core M/N 矩阵、固定 4×4 M/K+K/N K-shard collective grid、自然输出 frontier、
opaque custody，以及已有 inventory 到 core0/all-core row-shard 的 transition lower bound。

但它没有 issue #48 提议的独立 `transition_cost(...)` API，只有
`estimate_transition(...)`，后者仍可返回 `unknown`。此外，旧 optimizer 的
`xpu_roofline` adapter 尚未迁移至新的 `archlab` API；故旧 `caba33d3` 的复杂 PT2
capability sweep 只能作为旧版基线，不能直接当作 2.7.2 的 coverage 结论。

## 验收方法

测试使用发布 wheel 的公开 API：

```python
from archlab.application.placed_block import open_placed_block
from archlab.application.placed_block_contracts import (
    PhysicalPlacement, SourceInventoryEntry,
)
```

请求均显式声明 `source_inventory` 和 `requested_inputs`，使用
`requested_outputs=None` 获取自然 frontier，并用 `max_candidates=None` 穷尽当前发布目录
的 implementation candidates。机器可读结果在：

```text
artifacts/archlab_272_release_probe.json
scripts/probe_archlab_272_release.py
```

## 已实测能力

### Pointwise、自然输出与 custody

BF16 ReLU `[32,128]`，输入 core0 DRAM、目标 core0 RSRAM：

| 项目 | 结果 |
|---|---|
| evaluate | 成功 |
| latency | 278.125 ns |
| candidate search | 1/1，`truncated=false` |
| 自然输出 | core0 RSRAM complete value |
| custody | 返回 opaque custody signature |

### 固定 K-shard matrix grid

BF16 `A[32,128] @ B[128,128]`，输入分别为 `A: row→M,col→K`、
`B: row→K,col→N` 的 all-core RSRAM inventory：

- mapping：`fixed_k_sharded_grid`；
- 实现：`GENERIC_BF16_DENSE_GATHER_FULL_K_NATIVE_FANOUT:tensor`；
- candidate search：200/200，`truncated=false`；
- 自然输出 frontier：

| 输出 | latency |
|---|---:|
| core0 DRAM collector | 660.9375 ns |
| all-core RSRAM member-regions，row→M、col→N | 243.75 ns |

all-core 返回带真实 16-member custody，并非仅改变 placement label 的免费重分片。

### 三种 all-core GEMM 输入语义

同一数学、A4E、all-core RSRAM、`max_candidates=None`：

| 输入 | mapping | 最快自然输出 | ArchLab latency |
|---|---|---|---:|
| X replicated，W replicated | fixed full-K cells | all-core RSRAM | 2082.8125 ns |
| X row→M，W col→N（EE） | fixed full-K cells | all-core RSRAM | 567.1875 ns |
| X row→M/col→K，W row→K/col→N（II） | fixed K-sharded grid | all-core RSRAM member-regions | 243.75 ns |

当前形状下的 ArchLab 模型排序为：`II < EE < replicated`。

### 与 gem5 的同形相对关系

为避免旧实验混用 shape，本轮 ArchLab probe 已改为 BF16
`[128,128] @ [128,128]`，输入/输出为同一 A4E 4×4 all-core ownership。gem5 使用此前
已数值验证的 16-core TileLang implementations：EE local GEMM、II 双 K-panel all-gather
GEMM，以及 replicated-input/replicated-output GEMM。

| placement | ArchLab 2.7.2 最快可比较自然输出 | gem5 cycles | 两侧排序 |
|---|---:|---:|---|
| replicated × replicated | 2270.3125 ns | 15388 | 最慢 |
| EE：X row→M，W col→N | 582.8125 ns | 6406 | ArchLab 第二；gem5 最快 |
| II：X M/K，W K/N | 406.25 ns | 7819 | ArchLab 最快；gem5 第二 |

因此出现明确的 pairwise reversal：

```text
ArchLab 2.7.2: II < EE
gem5:             EE < II
```

该结论仅适用于上述固定 shape、BF16、16-core ownership、member-region natural output 和
当前实现；ns 与 cycles 不直接相除。它证明当前 ArchLab 计时/实现模型与 gem5 的相对
ranking 不一致，而不是只存在固定比例偏差。

## Transition 接口（issue #48）

2.7.2 有：

```python
estimate_transition(source_inventory=..., requested_inputs=...)
```

没有：

```python
transition_cost(...)
```

对 BF16 ReLU `[32,128]` 的 6 个公开可编码 state，枚举 36 个 source/target pair：

| status | pair 数 |
|---|---:|
| supported | 33 |
| unknown | 3 |
| infeasible | 0 |

unknown 原因均为：`reshard needs a supported rectangular SRAM target`。

已验证：core0 DRAM identity 返回 0 ns；core0 DRAM→core0 RSRAM、core0 DRAM→all-core
row-shard RSRAM 都返回 12.5 ns lower bound。新版旧式 estimate 覆盖有所改善，但仍不能
满足 #48 所需“每个 pair 给 finite cost 或 explicit infeasible、无 unknown”的接口合同。
optimizer 必须继续把 `unknown` 送往完整 `evaluate`。

## Public placement 边界

`PhysicalPlacement` 的公开字段是：

```text
memory, owner, mesh_shape, axis_bindings, replication_axes,
local_format, value_state
```

它支持独立 row/col mesh axis binding 与复制，但没有 TileLang `mesh_as_line` 的独立字段。
因此 `mesh_as_line` 不能安全映射为 `full_shard(axis, axis)`；迁移 adapter 时应继续将其
标为 `unsupported_by_archlab_contract`，直至发布明确的线性 core-id placement encoding。

K-shard 的已实测能力仅为固定 4×4 M/K、K/N grid。不能据此推出任意单边 K-shard、任意
region assembly、alias 或 output reshard 都受支持；它们必须携带真实 inventory/custody
单独 evaluate。

## 与旧版证据的关系及下一步

### 复杂 PT2 的新版 atomic placement sweep

迁移后的 ArchLab adapter 已对两个复杂 PT2 重新执行 per-operation atomic probe 和完整输入
placement 笛卡积 sweep：

| workload | atomic kernels | 输入组合 | supported | unsupported contract | infeasible |
|---|---:|---:|---:|---:|---:|
| MiniMax Dense FFN | 11 | 767 | 113 | 596 | 58 |
| GLM52 ResidualNorm | 16 | 592 | 62 | 448 | 82 |

MiniMax 的 11 个 atomic kernel 都可在独立 DRAM boundary 下 evaluate，但 placement 支持域
仍仅为 113/767。GLM ResidualNorm 有 15/16 个 atomic kernel 可独立 evaluate，最终节点仍
需要真实旁路 custody；其 placement 支持域为 62/592。新版没有让复杂 physical placement
限制自动消失。

对应工件：

```text
artifacts/archlab_272_atomic_minimax_dense_ffn.json
artifacts/archlab_272_placement_minimax_dense_ffn.json
artifacts/archlab_272_atomic_glm52_residual_norm.json
artifacts/archlab_272_placement_glm52_residual_norm.json
```

旧版 `xpu_roofline@caba33d3` 的实验保留为迁移前基线；上述四份工件才是 2.7.2 新版
复杂 workload 的覆盖率结论。

### 完整 block exact experiment（不开 beam）

使用迁移后的 `run_physical_pt2_experiment.py --archlab-root`，full domain、retain output、
preplaced input、transition preselection 与 mapping-baseline pruning 全开、beam 关闭：

| workload | kernels | host budget | 结果 |
|---|---:|---:|---|
| GLM52 ResidualNorm | 16 | 600 s | exact complete，1854 ns |
| MiniMax Dense FFN | 11 | 600 s | timeout，不报告 partial winner |

GLM exact run 处理 1606 个输入组合、1038 次完整 placed-block query、91 个可行自然输出，
其中 357 次 transition estimate 为 unknown，仍按正确性要求进入完整 evaluate。

MiniMax 在 kernel_6 超时：此前已完整处理 kernel_0 至 kernel_5；kernel_5 有 100 个 entry
state、650 次 query、耗时约 219 s。kernel_6 在处理 1503 次 query 后达到 600 s 上限。
该记录是 exact-search scale/cost 的证据，不表示无可行路径，也不表示 ArchLab 接口拒绝该模型。

工件：

```text
artifacts/archlab_272_glm52_residual_norm_exact.json
artifacts/archlab_272_minimax_dense_ffn_exact.json
```

已完成 ArchLab adapter migration、两个复杂 PT2 的 atomic/full-placement sweep 和同形
GEMM gem5 ranking 对照。后续仍需补齐所有其他 PT2、真实 producer-custody replay 与
更多 shape 的交叉验证：

1. 将 optimizer adapter 的 imports、版本 pin、session builder 和 result decoding 迁移到
   `archlab`；
2. 保持完整 TileLang domain（包括 `mesh_as_line`）；
3. 重新执行每个 imported atomic kernel 的 full placement sweep；
4. 在 XPU/gem5 共同可表达的同 shape、同输入输出 boundary 上重做 numerical/ranking 验证；
5. 单列 `unsupported`、`infeasible`、`unresolved` 和 budget exhaustion。

当前结论是：ArchLab 2.7.2 发布包已在隔离环境及 optimizer DP 中验收 full-K、K-shard
grid、自然 frontier/custody、复杂 PT2 atomic placement 与多数公开 transition estimate；
独立 transition-cost catalog 与 mesh-as-line public encoding 尚未观察到。对于已测 128³
GEMM，ArchLab 与 gem5 出现了 II/EE 排序反转。
