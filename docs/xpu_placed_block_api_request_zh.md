# 给 XPU 负责人的 Placed-Block Cost API 需求

## 背景

Tensor Placement Optimizer 已经能够：

- 从 PT2 构建 block/kernel 语义；
- 枚举每个 tensor 的 physical placement；
- 用 DP 选择下一 kernel 的目标 input placement；
- 跨 kernel 保存 XPU 返回的 opaque custody artifact。

目前 XPU 公共接口能够接受 DRAM、core0 和部分已验证的分片输入，但不能统一表达：

```text
数据当前 physical placement
    → kernel 要求的 input physical placement
    → XPU 内部 compute mapping
```

缺失的是一个应用层 placed-block cost API。Optimizer 不希望直接构造 XPU 的
`MappingRule`、`PhysicalShardPlacement`、collective 或 physical task。

## 最小公共接口

建议在 XPU application 层增加一个窄接口：

```python
session = open_placed_block(
    exported_program_or_semantic_block,
    hardware_reference,
    scheduler="greedy",
)

results = session.evaluate(
    source_inventory={...},
    requested_inputs={...},
    requested_outputs={...},  # 可选；省略时返回自然 output frontier
)
```

PT2/SemanticProgram 只在 `open_placed_block` 时导入一次。DP 会对同一个 block
调用大量 placement 请求，因此不能每次重新导入 PT2。

## 输入 Contract

### PhysicalPlacement

公共 placement 只需要描述物理事实，不暴露 mapping policy：

```python
PhysicalPlacement(
    memory="rsram",                 # dram / rsram
    owner="all_cores",             # global / core0 / all_cores
    mesh_shape={"row": 4, "col": 4},
    axis_bindings={"row": "M", "col": "K"},
    replication_axes=(),
    local_format="row_major",
    value_state="complete",
)
```

需要覆盖：

```text
global DRAM complete
core0 RSRAM complete
all-core replicated
row-only shard
col-only shard
row/col 二维 shard
row、col 同时绑定同一 tensor axis
```

第一版不要求公开 partial value。kernel 内部 partial 及其 completion 由 XPU 自己
处理，外部 output 必须是 complete tensor。

### SourceInventoryEntry

```python
SourceInventoryEntry(
    placement=PhysicalPlacement(...),
    custody=None | OpaqueCustodyHandle,
)
```

- graph 初始输入允许只有 placement，没有 producer custody；
- 前一 kernel 的 output 应携带 XPU 返回的 opaque custody；
- XPU 必须能够消费“外部声明的 all-core replicated/mesh inventory”，不能要求它
  一定来自同一进程内的 producer pipeline。

### Requested Inputs

`requested_inputs` 是 optimizer 搜索选择的 kernel 输入 physical placement：

```text
source placement：数据现在实际在哪里
requested placement：本次 kernel 希望使用的边界形式
compute placement：XPU 内部选择，不由 optimizer 指定
```

XPU可以通过完整 materialization、AllGather、broadcast、reshard、SUMMA 或 streaming
满足请求。

## XPU 内部职责

对于一次请求，XPU内部搜索：

```math
min_{trans, mapping} Makespan(trans ∪ execute(block, mapping))
```

必须在同一个 schedule 中计价：

- source 到 requested input 的 trans；
- kernel compute mapping；
- kernel 内部通信；
- output materialization；
- 通信与计算重叠以及资源冲突。

不能要求 optimizer 使用：

```text
MappingRule
execution_group_id
recipe ID
PhysicalTask
BoundaryTensorState
collective primitive
```

这些均应留在 XPU 内部。

## 返回 Contract

```python
PlacedBlockCostResult(
    feasible=True,
    latency_ns=259,
    retained_inputs={
        "x": RetainedValue(
            placement=PhysicalPlacement(...),
            custody=OpaqueCustodyHandle(...),
        ),
    },
    outputs={
        "y": ProducedValue(
            placement=PhysicalPlacement(...),
            custody=OpaqueCustodyHandle(...),
        ),
    },
    evidence_digest="...",
    metrics={...},
)
```

要求：

- `latency_ns` 是 trans + compute 的联合 makespan；
- retained placement 必须反映执行后实际长期存在的 placement；
- streaming 临时视图不能伪装成 retained placement；
- output placement 必须由 terminal custody 证明为 complete；
- custody handle 对 optimizer 不透明，但必须提供稳定的 cache/signature key；
- 省略 `requested_outputs` 时，返回每个可观察 complete output state 的最优结果。

## 错误边界

公共 API 应区分：

```python
UnsupportedPlacementContract   # XPU 尚未实现该 placement/trans
InfeasiblePlacementTransition  # 语义明确，但硬件/容量/路由不可行
InvalidPlacementRequest        # 请求本身不合法
InternalXpuError               # 实现缺陷，必须向上抛出
```

不要把所有 `Exception` 都转换成普通 infeasible。否则 optimizer 会把 XPU 实现错误
误认为候选成本较差或不支持。

## 最小验收案例

### 1. Replicated external inventory

```text
source：all-core replicated RSRAM
requested：all-core replicated RSRAM
kernel：pointwise
```

XPU 应选择每个 member-local complete copy，而不是报 ordinary root READ 无法选择。

### 2. 二维 shard 输入

```text
A[M,K]：row→M, col→K
B[K,N]：row→K, col→N
kernel：MatMul
```

XPU 应选择 SUMMA 或明确返回 typed unsupported/infeasible。

### 3. 跨 kernel custody

```text
MatMul → H@sharded RSRAM → SiLU
```

consumer 应直接使用 producer custody。当前原型已验证：

```text
DRAM handoff：377 ns
custody handoff：259 ns
whole program：259 ns
```

### 4. Reshard

```text
source：row shard
requested：col shard
kernel：下一计算 kernel
```

返回必须包含真实 reshard + kernel 联合 cost，并说明执行后保留哪个 placement。

## 非目标

第一版不要求：

- XPU暴露内部 recipe 搜索空间；
- optimizer 控制 mapping policy；
- 跨 kernel partial value；
- 修改现有 scheduler 或 physical IR；
- 一次实现所有动态 shape、MoE routing 和 cache mutation。

最小改动应位于 XPU application/adapter 层：复用现有 PT2 importer、entry boundary、
mapping、scheduler 和 terminal custody，只增加一个稳定的 placed-block 请求/结果边界。
