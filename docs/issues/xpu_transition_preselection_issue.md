# [placed-block] 增加便宜的 placement 转换成本下界预选接口

## 背景与目标

Tensor placement optimizer 使用分层 DP。状态携带所有仍活跃 tensor 的 physical placement 与 custody；每层调用 placed-block evaluate 后，按完整下一状态保留最低累计成本。

当前需要在完整 XPU mapping/候选比较/联合排程之前，便宜地判断一个输入 placement 转换请求是否已经不可能改善已有方案，以减少完整 evaluate 调用。此需求独立于 #25 的 compute mapping / K 分片 grid 能力。

首版只增加转换成本预选接口。现有 evaluate、输出 frontier、retained_inputs、next_inventory 和 state_signature 合同继续承担完整计算、返回与状态管理；不要求新增计算成本拆分接口、目标状态预判接口或新的排程器。

## 建议接口

名称可以按现有公开 API 命名规范调整，以下为语义提案。

```python
estimate = session.estimate_transition(
    source_inventory=actual_live_inventory,
    requested_inputs=target_input_placements,
)
```

沿用 evaluate 的 SourceInventoryEntry / PhysicalPlacement 类型和实际逻辑端口绑定规则。source_inventory 包含全部存活数据及真实 custody、value/version、geometry、alignment；不能删掉旁路库存来绕开容量。

建议返回结构化结果。

```json
{
  "status": "supported",
  "lower_bound_ns": 12,
  "reason": "mandatory boundary transfer lower bound"
}
```

status 至少区分 supported、unknown、infeasible。

- supported 表示本次输入边界转换存在可用于筛选的下界，不保证整个计算块可执行。
- unknown 表示暂不支持该转换的预估，或无法便宜地得出可靠下界。lower_bound_ns 为 null；调用方继续正常 evaluate，也可在剪枝公式中保守按零处理。
- infeasible 仅在已经证明输入边界转换不可行时使用；计算候选尚未搜索、预算耗尽、预估器暂不支持都不能伪装成 infeasible。
- 非法请求、身份矛盾和内部错误沿用现有 typed error 约定，不吞成 unknown。

## 成本与 identity 约定

1. 返回值是必需 placement 转换成本的非负下界，单位 ns。对于该输入转换请求下任一成功的完整 evaluate 结果，必须满足 lower_bound_ns <= 完整联合 latency_ns。不得对带重叠的各 tensor 搬运时延简单求和，产生不安全的下界。
2. 当某个已有真实 materialization 已满足 requested placement，且 geometry、value/version、local_format、alignment 等均兼容时，placement 转换成本为零。全部输入均为这种 identity 转换时返回 supported/0。
3. 相同 placement 名称但库存并不满足合同，不能据名称直接返回可复用。错误的值版本、缺失区域、无效 custody 等按原合同检查。
4. identity 的零只指 placement 转换。计算内部 RSRAM→ASRAM/WSRAM 供数、实现内通信、计算及输出发布仍由现有 evaluate 正常收费；不要求 identity evaluate 总成本为零。
5. 若没有更强的可证明下界，允许返回 supported/0。独立转换方案的可行耗时通常是转换方案的上界，不能未经证明作为剪枝下界。
6. 同次请求可以复用已有合法副本、同一 backing 的关系应由现有边界 owner 判断，避免重复计费。此接口不修改库存、不创建可执行 custody，也不执行完整计算 mapping/联合调度。复用现有边界能力和硬件事实，不新增私有计时公式或硬件参数。

## 调用方如何使用

先使用现有 evaluate 请求当前输入 placement，建立不转换路径的可行累计上界。当前输入已经满足 requested placement 时，现有入口应不引入 placement 转换；必要内部供数仍计入。

对转换候选先调用 estimate_transition。若前缀成本为 D_i(s)、转换下界为 L，则在下面情况可以跳过完整 evaluate。

- D_i(s) + L >= U(s')，且调用方已证明该候选与已有基线对应同一完整可比较目标状态。只按输出 placement 相同不足以判断等价。
- 使用全局完整路径上界 U 时，可用 D_i(s) + L > U 做保守剪枝，保留等价最优候选。

否则继续调用现有 evaluate，按真实联合成本及返回的完整状态更新 DP。首版不要求 XPU 新增 s' 预测接口；目标状态不明确时不能把上述按状态比较扩大使用。

例：同一可比较目标状态已有累计成本50，来源状态前缀10。候选转换下界45时，10+45>50，可跳过该完整请求；下界12时继续 evaluate。预选只改变调用数量，不替换真实联合求值结果。

## 与 #25 及候选预算的关系

截至维护者在 #25 的 2026-12-04 回复，teams/milestone@ac378e6d8 已引入 evaluate(max_candidates=32)，None 为显式全枚举，并报告 metrics.search。预选器应独立于候选是否被默认预算截断；它的下界不能漏掉可能更便宜的合法实现后再声称安全。预算耗尽继续使用 PlacementSearchBudgetExhausted，不能当作转换不可行。

## 有限验收建议

- 单核 DRAM/RSRAM identity，已有多副本中存在满足目标的副本，结果为零且输入库存未改变。
- 固定几何 DRAM↔SRAM，确认所有成功 evaluate 结果的联合时间均不低于该下界。
- 两输入及共享 backing，覆盖搬运重叠与已有副本复用，不重复相加导致高估。
- 同名 placement 但 value/version、geometry 或 alignment 不满足，保留真实拒绝或错误。
- 当前尚未支持的 reshard 返回 unknown，正常 evaluate 仍可执行或给出其原始 typed diagnostic。
- 在有限全枚举问题上比较预选开/关，完整状态最优成本及可行集合一致。
- 固定同一图、硬件、请求与缓存条件，报告预选宿主耗时、完整 evaluate 宿主耗时及节省的 evaluate 次数。先证明便宜，不预设未经验证的速度目标。

## 当前调用侧证据与范围

正式适配基线为 XPU 2.7.1 / 10af8df5694d；独立试验树已测试 83f659d1f。上述两个 2026-12-04 新提交目前仅核对维护者回复，调用方尚未完成复测。

full-domain mimic 的真实缩小 block 中，GLM residual norm 一次 exact 搜索约89,474次成本请求，约66.3秒用于模拟成本接口，状态处理约2.6秒；Dense FFN / DeepSeek 在300秒预算仍未完成。mimic 是合成成本，以上只说明预选需求的调用规模，不能作为 XPU 时延/准确率或新接口加速验收。

这是公开 API 功能需求，请维护者确认接口命名、下界保证及首批支持的转换范围。
