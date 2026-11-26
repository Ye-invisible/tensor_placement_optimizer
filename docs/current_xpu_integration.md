# XPU Placement 评估接口需求

## 背景

我们在外部做跨 kernel 的 tensor placement 搜索。Optimizer 会给出一个
候选方案：

```text
当前 kernel/region 的计算内容
+ 输入 tensor placement
+ 可选的输出 tensor placement 约束
```

然后需要询问 XPU：这个方案是否可行、最优执行时间是多少、实际输出
placement 是什么。

目前 adapter 需要自己构造部分 `SemanticProgram`、选择 `mapping_mode`、
转换 `BoundaryTensorState`，并在运行后检查输出。这使 adapter 与 XPU 内部
mapping 逻辑耦合较深。

我们希望 XPU 提供一个更直接的 placement cost 接口。

## 希望提供的接口

接口形式可以类似：

```python
result = evaluate_placement(
    program=program,
    input_placements=input_placements,
    output_placements=output_placements,  # 可选；None 表示由 XPU 选择
    hardware_reference=hardware_reference,
    scheduler="greedy",
)
```

其中 `program` 可以接受 XPU 已支持的任一种计算输入：

- `torch.export.ExportedProgram` / PT2；
- XPU 已导入的 `SemanticProgram`；
- XPU 已切分的某个 stage/region。

对于 DP 大搜索，推荐 PT2 只导入一次，之后反复传入已有 region 或
`SemanticProgram`，避免每个候选重新解析 PT2。

`output_placements` 应当是可选参数：

```python
output_placements=None
```

表示调用方不固定输出 placement，由 XPU 在所有合法
implementation/mapping/output placement 中选择总时间最低的方案，并通过
返回值报告实际输出 placement。

## Placement 需要表达什么

Optimizer 希望传递物理边界要求，而不是 XPU recipe 或 `mapping_mode`。

最小 placement 信息包括：

```python
TensorPlacement(
    tensor_id="hidden",
    memory="rsram",
    axis_bindings=(
        ("row", "M"),
        ("col", "N"),
    ),
    partial=None,
    local_format="row_major",
)
```

需要支持的基本情况：

- replicated；
- 单个物理轴切分 tensor axis；
- row、col 分别绑定不同 tensor axis；
- row、col 共同线性切分同一个 tensor axis；
- reduction 后的 partial tensor；
- DRAM、RSRAM 等边界存储位置。

具体字段名称可以由 XPU 侧决定。关键是调用方描述“希望 tensor 处于什么
状态”，而不是指定 XPU 内部使用哪个 implementation 或 mapping recipe。

## XPU 内部负责什么

收到输入 placement 和可选的输出 placement 约束后，希望 XPU 内部负责：

1. 从 PT2 或已有语义对象获得计算图；
2. 找出所有能够满足输入边界和可选输出约束的
   implementation/mapping；
3. 生成必要的 COPY、reshard、collective 和 buffer；
4. 运行 scheduler；
5. 在所有可行实现和输出 placement 中返回最低时间；
6. 返回实际产生的输出 placement。

Optimizer 不希望自行枚举：

- `core0`；
- `all_cores_batch`；
- `all_cores_query`；
- implementation key；
- recipe ID。

这些应当是 XPU 在固定 placement 条件下的内部选择。

## 返回结果

建议返回：

```python
PlacementEvaluationResult(
    feasible=True,
    latency_ns=257,
    output_placements=(...),
    selected_mapping=...,
    diagnostics=(),
)
```

其中至少需要：

- `feasible`：placement 组合是否可实现；
- `latency_ns`：包含计算、搬运、通信和调度的总时间；
- `output_placements`：XPU 实际产生的边界状态；
- `diagnostics`：不可行原因。

`selected_mapping`、trace 和详细 metrics 可以作为可选调试信息。

## 与当前接口的差异

当前 XPU 已经具备：

- PT2 导入；
- `SemanticProgram`；
- `BoundaryTensorState` 输入；
- mapping、物理任务生成和 scheduling；
- terminal custody。

当前主要缺少的是一个统一的公开入口，把这些能力组合成：

```text
PT2/region
+ 固定输入 placement
+ 可选输出 placement 约束
→ 最低 XPU cost
```

输出有两种调用方式：

```text
固定输出 placement：
  只在满足该输出状态的方案中取最低 cost

不固定输出 placement：
  XPU 自行选择最低 cost 方案，并返回实际输出状态
```

尤其是输出侧，目前 `output_destinations` 主要描述目标 memory，无法直接
表达完整的 axis binding、partial 状态和 local format。

我们希望补的是这一层薄接口，不希望修改 PT2 importer、硬件模型、recipe
或 scheduler。

## 最小验证

以 PT2 中一个 MatMul region 为例：

```text
输入：
  x      = DRAM replicated
  weight = DRAM replicated

输出方式一（固定）：
  y = RSRAM，row/col 共同切分 M

输出方式二（不固定）：
  output_placements = None
```

调用一次 placement 接口后，XPU 应：

- 判断该 placement 是否可行；
- 自己选择兼容 mapping；输出未固定时同时选择输出 placement；
- 返回完整执行时间；
- 返回 y 的实际 placement。

外部 optimizer 只比较不同 placement 请求的 cost，不参与 XPU 内部 mapping。
