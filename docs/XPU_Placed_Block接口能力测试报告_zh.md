# XPU Placed-Block 接口能力测试报告

日期：2026-12-11

## 结论

XPU placed-block API 已可作为“固定输入 placement -> 自然输出 frontier”的 cost/custody
provider；它不能在当前冻结 revision 中覆盖所有 TileLang 11-state all-core placement
及 MLA 自动合段的 distributed matrix localization。

本报告只陈述 XPU simulated placement/scheduling 接口能力，不把其 ns 与 TileLang/gem5
cycles 或真实设备时间混算。

## 环境与对象

```text
optimizer: /home/yesimeng/tensor_placement_optimizer
XPU revision: caba33d3f2877aa2973ad7a019222bf336925956
hardware: A4E, row x col = 4 x 4
workload: examples/pt2_real_blocks/mla_q_kv_a_projection.pt2
segment: automatic partition（projection + three typed split/materialize outputs）
```

实验域 `distributed` 定义为：

```text
global DRAM:       1 state
all-core RSRAM:   11 TileLang states
core0 RSRAM:       excluded
```

其中两个 all-core state 是 `mesh_as_line`，它们是 TileLang 的线性 core-id 分片，
不是 row/col 同轴 full shard 的别名。

## 测试接口

```python
session.evaluate(
    source_inventory=actual_inventory_with_custody,
    requested_inputs=selected_input_placements,
    requested_outputs=None,
)
```

省略 `requested_outputs` 是本测试的关键：API 返回自然形成的、相互兼容的完整输出
inventory frontier。optimizer 不枚举输出 placement。

另测 transition 下界接口：

```python
session.estimate_transition(
    source_inventory=actual_inventory_with_custody,
    requested_inputs=target_input_placements,
)
```

它只用于安全预选；返回 `unknown` 时必须回退到完整 `evaluate`。

## 能力矩阵

| 能力 | 状态 | 实测结论 / 限制 |
|---|---|---|
| PT2 import 与 automatic partition | 通过 | MLA 可导入并形成一个自动 stage。 |
| DRAM replicated placement 编码 | 通过 | XPU 可生成 core0 compute mapping。 |
| core0 RSRAM placement 编码 | 通过 | 本报告的 `distributed` 实验域刻意排除它。 |
| all-core row/col placement 编码 | 部分通过 | 11 个 TileLang all-core state 中有 9 个可编码。 |
| `mesh_as_line` 编码 | 不支持 | 2 个 state 返回明确 infeasible；不能错误转换成 full shard。 |
| 自然输出 frontier | 通过 | `requested_outputs=None` 被 XPU 接受，返回完整兼容 inventory。 |
| XPU natural output 的 domain 过滤 | 通过 | XPU 返回 core0、但 optimizer 域排除 core0 时，该返回项被过滤而非异常终止。 |
| MLA 自动合段的 all-core matrix localization | 不支持 | 可编码 all-core 输入 probe 返回 `placed matrix localization requires one contraction`。 |
| MLA `distributed + preplaced + retain` 完整首层 | 无可行结果 | 144 初始输入组合均未形成落在 DRAM/all-core 域内的自然输出 frontier。 |
| transition estimate | 部分通过 | 有实际 region/custody receipt 的 pair 可给下界；缺少 region assembly receipt 时返回 `unknown`。 |

## 11-state 与公共 contract 的差异

物理 domain 保留全部 11 个 all-core TileLang 状态，是为了不改变 TileLang 语义。公共
XPU contract 只可表达其中 9 个：`mesh_as_line` 不可表达时必须在进入 XPU 前明确拒绝。

这不是 optimizer domain 缺失，而是 backend contract 表达能力缺失。将其伪装为
`full_shard(axis, axis)` 会在 ragged geometry 下改变 ownership，因此不可接受。

## MLA 探测结果

运行：

```bash
PYTHONPATH=src .venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
  examples/pt2_real_blocks/mla_q_kv_a_projection.pt2 \
  --placement-set distributed \
  --initial-input-policy preplaced \
  --output-policy retain \
  --segmentation auto \
  --host-timeout-seconds 600 \
  --output /tmp/mla-natural-distributed-preplaced-retain.json
```

在自然输出 adapter 下，记录为：

```text
entry initial states: 144
identity requests:    144
transition requests:    0
full XPU evaluates:   144
feasible results:       0
elapsed:              ~1.52 s
```

`preplaced` 使每组初始 placement 都是无转换 identity 请求，因此首层没有 transition
可供 transition-preselection 剪枝。XPU 的自然 core0 输出不能进入 `distributed` domain；
可编码 all-core 输入则在 MLA 的“一个 contraction 加三路输出物化”自动合段中被上面的
matrix-localization contract 拒绝。

此前固定输出枚举会将约 10 个可编码输入 placement 与三个约 10-state 输出 domain
交叉，形成约十万次后端请求并耗时约 439 秒。该行为已经移除；它不是正确的 placement
优化定义。

## 复现与回归

自然输出 adapter 的关键回归：

```bash
PYTHONPATH=src .venv-pt2/bin/python -m unittest \
  tests.test_xpu_placed_block.XpuPlacedBlockProviderTests.test_matrix_block_uses_public_result_and_evidence \
  tests.test_xpu_placed_block.XpuPlacedBlockProviderTests.test_matrix_capacity_lower_bound_prunes_before_xpu_schedule \
  -v
```

本轮上述两项通过。完整回归仍应在提交前运行：

```bash
PYTHONPATH=src .venv-pt2/bin/python -m unittest discover -s tests -v
```

## 后续接口需求

要得到真正的 MLA all-core recommendation，需要 XPU 至少补齐其一：

1. 支持“distributed contraction + 多路 slice/materialize 输出”的 matrix localization；或
2. 按真实 launch 边界拆成 `projection` 与 `typed split`，并允许 projection 的 all-core
   自然输出 custody 被下一 stage 消费；或
3. 提供不调度的 mapping-capability preflight，使 `preplaced` 首层能在完整 evaluate 前
   过滤无 mapping 的输入 placement 组。

第 3 项只能减少 probe 成本，不能让当前不支持的 distributed mapping 变为可行。第 1 或
第 2 项才是 all-core 路径可执行的条件。
