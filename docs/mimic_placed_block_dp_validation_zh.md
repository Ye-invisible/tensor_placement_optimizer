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
Mimic output custody 使用确定性随机的 `"0"` / `"1"` 两个等价类；evidence digest
仍按完整请求和结果生成。这样可以压测 custody 影响 cost，同时允许等价 DP state 合并。

Optimizer 的 workload 必须是 PT2。block、kernel、tensor、graph input/output 均由
现有 PT2 importer 和 kernel partitioner 提取，不接受用户手写的 YAML 计算图。mimic
只替代 XPU placed-block cost provider，不参与定义或改写计算图。

运行并记录一次搜索：

```bash
PYTHONPATH=src .venv-pt2/bin/python examples/run_mimic_dp_proof.py \
  path/to/exported_program.pt2 \
  --seed 42 \
  --output-mode best \
  --record /tmp/mimic_dp_record.json
```

默认运行 exact DP。较大的 PT2 可以显式添加 `--beam-width N` 控制每个 kernel
边界保留的 Top-K state；此时结果是近似搜索，不再声明全局最优。

`--output-mode best` 只记录最优路径的总时间，以及每个 kernel 的 source、requested、
retained 和 output placement 与单步时间。`--output-mode all` 额外记录所有实际评估
的请求、完整 output placement frontier 和每个结果的时间；真实 block 的文件可能很大。

主搜索前先用 beam-1 生成一条完整可行 baseline，作为 latency 上界。transition cost
非负，因此累计 latency 严格超过 baseline 的 partial state 可以安全删除。每次状态更新
按以下顺序处理：删除 dead tensor/custody、检查 storage-domain 聚合容量、提前检查已无
未来 consumer 的 required output、生成 state signature 并合并。上述剪枝不会削弱
exact 模式的全局最优保证。
已知完整可行方案的 latency 可以用 `--upper-bound-ns N` 直接传入，此时跳过 beam-1；
调用方必须保证该上界来自相同 PT2、硬件、seed/provider 配置下的真实可行方案。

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

## 论文证据矩阵

`scripts/run_mimic_evidence.py` 将三类证据写入一个 JSON。

1. 2-kernel、2-placement、多个 seed 的 exact DP 与独立固定路径穷举对照。
2. 4-kernel、3-placement 下 beam width 1/2/4 相对 exact DP 的质量与查询数。
3. beam-1 可行解作为上界时，exact DP 的最优值保持不变，并记录安全剪枝数量。

运行：

```bash
PYTHONPATH=src .venv-pt2/bin/python scripts/run_mimic_evidence.py \
  --seeds 20 \
  --output artifacts/mimic-evidence.json
```

其中 correctness 可以作为算法正确性主表，beam 与 upper-bound 结果用于搜索消融。
这些实验只证明有限 placement 图上的求解性质，不用于声明真实硬件加速比。

当前 20-seed 结果：

| 配置 | 命中 exact | 平均 / 最坏代价比 | 平均 query |
|---|---:|---:|---:|
| beam-1 | 8/20 | 1.214 / 2.102 | 12 |
| beam-2 | 18/20 | 1.003 / 1.033 | 21 |
| beam-4 | 20/20 | 1.000 / 1.000 | 39 |

exact DP 与独立穷举为 20/20 一致。加入 beam-1 可行上界后仍为 20/20 相同最优值，
平均 query 减少 46.0%，共安全剪去 1444 个超过上界的 label。原始 JSON 位于
`artifacts/mimic-evidence.json`，可以用上述命令重新生成。
