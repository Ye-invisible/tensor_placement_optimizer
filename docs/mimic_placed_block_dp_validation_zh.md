# Mimic Placed-Block DP 正确性验证

`MimicPlacedBlockCostModel` 模拟 XPU placed-block cost API。输入包括当前
physical inventory 和 requested input placement，返回完整 output placement
frontier、实际 retained input placement、opaque custody key、latency 和 evidence
digest。

公共模拟接口严格使用交付给 XPU 负责人的调用边界：

```python
session = open_placed_block(
    exported_program_or_semantic_block,
    hardware_reference,
    scheduler="greedy",
)

results = session.evaluate(
    source_inventory={
        "A": SourceInventoryEntry(
            placement=source_placement,
            custody=optional_opaque_handle,
        ),
    },
    requested_inputs={"A": target_placement},
    requested_outputs=None,
)
```

`requested_outputs=None` 返回完整 output placement frontier；传入显式 mapping 时只
返回该 output placement。公共结果使用 `PlacedBlockCostResult`、`RetainedValue` 和
`ProducedValue`，contract 错误使用四类独立异常，不会统一吞成普通 infeasible。

`MimicPlacedBlockCostModel` 只是现有 optimizer DP protocol 到上述公共 session API
的薄适配层。每个 block 的 session 只打开一次，DP 的每次 cost query 都调用
`session.evaluate(...)`。

模拟值由 `seed + 完整请求` 的 SHA-256 派生，不使用随调用顺序变化的随机数状态。
因此 DP 枚举顺序、缓存或剪枝不会改变同一个请求的 cost，记录文件也可以稳定重放。

运行并记录一次搜索：

```bash
PYTHONPATH=src python3 examples/run_mimic_dp_proof.py \
  examples/mimic_two_kernel.yaml \
  --seed 42 \
  --record /tmp/mimic_dp_record.json
```

正确性测试对 20 个 seed 分别执行两条独立路径：

1. `optimize_physical_placements` 运行 layered DP；
2. `execute_fixed_placement_plan` 穷举所有 input/output placement 路径。

测试要求 DP latency 严格等于穷举全局最小值。运行：

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_mimic_placed_block.py
```

这个测试证明的是：在 placed-block 返回值满足当前 contract、且未设置
`max_labels_per_stage` 近似剪枝时，DP 对生成的有限 placement 图得到全局最优解。
它不证明真实 XPU cost 或 placement contract 本身正确；接入真实 API 后应保留同样的
record/replay 和小规模穷举对照。
