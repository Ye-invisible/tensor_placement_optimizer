# [placed-block] Placement Transition Cost 接口与预选覆盖

## 问题

optimizer 在完整 placed-block `evaluate` 前需要知道：同一个逻辑 tensor 从
source placement 转换到 target placement 的成本。当前接口：

```python
estimate = session.estimate_transition(
    source_inventory=actual_live_inventory,
    requested_inputs=target_input_placements,
)
```

要求调用方传入真实 `SourceInventoryEntry`、custody、version、region 和
alignment。当前实现只在能够利用这些实际 region receipt 时返回安全下界；否则返回
`unknown`。

这使预选覆盖过低。实测 `teams/milestone@caba33d3` 的 4x4 rank-two all-core
placement 有 9 种状态、81 个 source/target pair：

```text
supported: 15
unknown:   66
```

66 个 unknown 均为：

```text
grid boundary reshards need actual region assembly receipts
```

在真实两段 Dense-FFN 的 full domain 第一段，1330 个 non-identity placement
请求中有 1304 个返回 unknown。optimizer 因此仍要执行昂贵的完整
placed-block evaluation，trans 预选几乎无法减少调用。

## 建议接口

建议将当前接口改为纯 placement transition cost 查询。第一版不强制调用方传入
custody 或 `source_inventory`：

```python
result = session.transition_cost(
    tensors={
        "activation": TensorDescriptor(
            logical_shape={"M": 32, "K": 64},
            dtype="bf16",
        ),
        "weight": TensorDescriptor(
            logical_shape={"N": 64, "K": 64},
            dtype="bf16",
        ),
    },
    source_placements={
        "activation": dram_replicated,
        "weight": dram_replicated,
    },
    target_placements={
        "activation": all_core_row_sharded,
        "weight": all_core_col_sharded,
    },
)
```

硬件、拓扑、带宽和转换规则由 placed-block session 固定。输入仅描述：

```text
tensor shape/dtype
source placement group
target placement group
```

接口不执行 kernel mapping、compute、output materialization 或完整 scheduler。
它也不创建 inventory、custody、COPY task 或 route。

## 返回结构

```python
PlacementTransitionCost(
    feasible=True,
    latency_ns=35.0,
    details={
        "activation": 18.0,
        "weight": 35.0,
        "aggregation": "max",
        "conversion_kind": "dram_to_grid_col_shard",
    },
    diagnostic="",
)
```

`latency_ns` 是 placement conversion 本身的确定成本，包含必要的 split、
replication、transfer 和目标 memory materialization。它不包含 kernel compute
mapping 或 compute cost。

多个 tensor 的联合转换成本由 XPU 聚合。XPU 可按硬件资源模型使用 `max`、sum 或
其他确定规则，optimizer 不自行累加。

对每个 XPU 发布的 placement pair，接口必须返回：

```text
feasible=True, latency_ns >= 0
```

不支持的 pair 返回：

```text
feasible=False, diagnostic=...
```

该接口不返回 `unknown`。XPU 不支持或未建模的 conversion 应从 placement
transition catalog 排除，或明确返回 `feasible=False`。

## Optimizer 使用

设：

```text
B(S) = source placement group S 的 identity mapping cost
B(T) = target placement group T 的 identity mapping cost
C(S, T) = transition_cost(S, T).latency_ns
```

optimizer 使用 margin ratio `m = 0.30`，只在下面条件成立时剪枝：

```text
C(S, T) + B(T) > B(S) + m * C(S, T)
```

margin 属于 optimizer policy，不由 XPU 固化。

## 最小验收

对 4x4、rank-two、BF16 tensor，覆盖：

```text
DRAM replicated <-> core0 RSRAM replicated
DRAM replicated <-> all-core row shard
DRAM replicated <-> all-core col shard
all-core row shard <-> all-core col shard
all-core shard <-> DRAM replicated
```

验收要求：

1. 已发布的 source/target pair 都返回有限 `latency_ns`。
2. identity pair 的 `latency_ns = 0`。
3. 不支持的 pair 明确返回 `feasible=False`，没有 unknown。
4. 相同 tensor geometry、placement pair 和硬件配置重复调用返回相同成本。
5. 接口不创建 inventory、custody 或 scheduler state。
6. full-domain 两段 Dense-FFN 报告完整 `evaluate` 调用数的下降。
