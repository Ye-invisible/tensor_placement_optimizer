# XPU Placed-Block Provider

## 接口

`XpuPlacedBlockProvider` 通过 XPU 2.7 placed-block API 为 physical DP 提供结果：

```python
results = cost_model.evaluate_fixed_inputs(
    kernel,
    tensors,
    current_inventory,
    current_artifacts,
    selected_input_placements,
)
```

输入是切分后的 XPU `stage.program` 和当前真实持久 tensor inventory。返回值是
按实际输出 placement 区分的 `PhysicalKernelCostResult` 列表。

## PT2 路径

有 Torch 的环境中：

```python
session = XpuOptimizationSession.from_request(...)
problem, domains, cost_model = session.build_physical_kernel_cut_problem()
result = optimize_physical_placements(problem, domains, cost_model)
```

流程为：

```text
PT2
  -> XPU import
  -> XPU partition_torch_operation_stages
  -> stage.program
  -> XpuPlacedBlockProvider
  -> XPU mapping/scheduling
  -> output physical placements + latency
  -> physical DP
```

Provider 不实现 SUMMA、delivery plan 或 compute mapping；这些仍由 XPU 负责。

## 当前可编码的 Placement

第一版只接受当前 XPU 已验证的三类状态：

```text
global DRAM，complete replicated
core0 RSRAM，complete replicated
all-core RSRAM，row/col 共同线性切分 tensor axis 0
```

第三类会规范化为 XPU 已支持的：

```text
flattened core=16 -> tensor axis 0
```

当前尚未形成完整端到端验证的状态包括：

```text
仅 row 或仅 col 分片
row/col 分别切不同 tensor axes
非 axis-0 分片
partial value
ASRAM/WSRAM
```

不支持的候选返回 `feasible=False`，不会伪造 XPU cost。XPU 可处理部分输入
delivery/conversion，并通过 `estimate_transition` 提供必要转换成本下界。

## 当前执行方式

对当前持久输入 placement，adapter：

1. 编码 XPU source inventory；
2. 由 XPU 在 kernel 内选择 direct、staging 或 streamed delivery；
3. 以 `requested_outputs=None` 查询 XPU 自然形成的完整输出 frontier；
4. 过滤不属于当前 optimizer domain 或违反显式最终约束的自然结果；
5. 以 XPU 实际 terminal placement/custody 作为下一 DP state；
6. 相同输出物理状态只保留最低 latency；
7. 将 XPU producer pipeline 作为 opaque artifact 交给下一 kernel。

DP 不再枚举一个必须在 kernel 前完整 materialize 的目标输入 placement。
DRAM staging、SUMMA panel delivery 等是 kernel-local sub-op，由 XPU 放进同一次
排程。需要跨 kernel 保留的转换，后续应作为独立 retained transition 建模。

当前 XPU 已支持自然 output frontier 查询；adapter 不枚举 output-domain 笛卡尔积。
接口能力与 MLA 的 distributed probe 见
[XPU Placed-Block 接口能力测试报告](XPU_Placed_Block接口能力测试报告_zh.md)。
