# 转换成本预选与 identity-first DP

本分支通过 XPU `teams/milestone@caba33d3` 的 `estimate_transition` 接口，在
physical DP 中执行转换成本预选。mimic 使用同一协议验证 DP 剪枝行为。

## 接口

mimic placed-block session 增加只读入口

```python
session.estimate_transition(source_inventory=source, requested_inputs=target)
```

返回 `TransitionCostEstimate(status, lower_bound_ns, reason)`。supported 必须携带非负整数下界，unknown/infeasible 必须省略下界。身份请求返回0，unknown继续完整求值，infeasible跳过该转换请求，内部错误向上传播。预选不创建输出frontier或custody，不追加完整evaluate记录。框架适配层的同名方法额外接收kernel/tensors/current inventory，以选择对应session。

## 搜索顺序与正确性范围

显式设置 `transition_preselection=True` 后，每一层先遍历所有入口状态的 identity 输入请求，再遍历非identity输入组合；同一请求只出现一次。已知完整baseline上界继续生效。

非identity请求先询问转换下界L。如果前缀累计成本g与L之和严格大于完整路径上界U，跳过完整evaluate。相等的候选继续求值。最后一层中的可行完整返回可以更新U，identity路径因此先为该层建立完整方案上界。中间层不根据“相同输出placement”推断完整状态等价，依然以XPU返回的placement/custody签名合并。

此版没有新增目标状态预测接口。因此 `g+L >= U(s')` 的任意中间层同状态提前支配判断尚未实现；只能在可确认完整路径上界的范围内安全筛选。没有外部完整上界时，中间层执行identity-first并检查转换可行性，直到最后一层才能利用新发现的完整路径上界。identity不可行不等于整层不可行，其余转换候选仍然枚举。

## Identity mapping baseline 预筛选

`mapping_baseline_pruning=True` 在同一层的 identity pass 后，按完整输入 placement 组缓存已观察到的最低 mapping 时间。之后笛卡尔积中的 `(source input group, requested input group)` 先取转换下界 `L`，再取 source 与 requested input group 的 identity baseline `B_source` 和 `B_requested`。若 `L + B_requested > B_source`，跳过完整 XPU 请求。

identity pass 对某个 requested input group 没有返回任何可行 mapping 时，将其标为 mapping-infeasible。所有指向这个 requested input group 的转换请求也跳过完整 XPU，因为转换只改变 source 到 requested placement 的交付，不能使该 placement 下不可行的 mapping 变为可行。

### 部分转换掩蔽系数

`transition_alpha` 控制转换下界中假定仍留在关键路径上的比例，默认 `1.0`：

```text
transition_alpha * L + B_requested > B_source
```

可通过请求的 `advanced.transition_alpha` 或命令行 `--transition-alpha` 设置
`0.8`、`0.6` 等值。该参数限定在 `[0, 1]`；较小值只会放松
mapping-baseline pruning、保留更多完整 XPU 查询，不改变 backend 返回的实际时延。
所有结果和逐层统计均记录实际使用的 alpha。

映射基线规则是启发式。即使固定请求的映射成本与来源无关，不同请求也可能产生不同的后继状态。当层较贵的布局可能节省后续转换。见[穷举反例](dag_oracle_zh.md)。CLI 和实验入口默认开启转换预选，关闭映射基线。历史数据沿用实验时的配置。

未启用预选、或后端没有estimate_transition时，沿用原请求顺序。预选与查询缓存分别控制，实验均关闭查询缓存。

## mimic 转换成本模型

原mimic对完整请求生成独立随机成本，无法据placement差异直接推导有用的正转换下界。为模拟新接口，增加显式参数 `transition_scale_ns`。

- 默认为0，保留此前成本、证据和行为。
- 正值时，对每个改变placement的输入，由seed、tensor名、source/target placement稳定生成1～scale的转换成本；identity为0。
- 多输入的模拟转换阶段允许并行，其成本取这些值的最大值；随后加上1～1000的合成计算成本。这个合成模型使预选返回的转换成本有数学上的下界保证。
- scale进入成本请求的证据身份和报告。同一scale/seed下开关预选采用完全相同的成本函数，不能与此前scale=0的旧结果直接比较。

这是用于验证搜索的合成模型，没有建立真实DMA带宽、网格通信或XPU调度时间预测。

## 运行

```bash
PYTHONPATH=src .venv-pt2/bin/python scripts/run_real_mimic_case.py \
  artifacts/deepseek_glm_inputs/glm52_dense_ffn.pt2 \
  --transition-scale-ns 10000 --transition-preselection \
  --timeout-seconds 120 \
  --output artifacts/transition_preselection/glm52_dense_ffn-on.json
```

关闭预选时删除 `--transition-preselection`，保持scale、seed、完整placement集合、最终DRAM要求、baseline和预算相同。报告包含逐层identity请求、预选次数、预选耗时、下界剪枝、unknown/infeasible及实际完整求值次数。

## 本轮结果

seed=42，scale=10000 ns，full domain，查询缓存关闭。各案例先运行关闭预选，再开启，案例之间并发，期间也有回归测试，耗时为单次观测。

| 案例 | 关闭预选exact | 开启预选exact | 开启后的完整求值次数 | 模拟最优成本 |
| --- | --- | --- | ---: | ---: |
| GLM residual norm | 73.45 s | 9.86 s | 5510 | 1201 |
| GLM Dense FFN | 120 s超时 | 55.23 s | 9007 | 687 |
| DeepSeek compressor | 120 s超时 | 51.08 s | 13181 | 648 |

三例开启后的exact均通过固定路径回放。Residual norm开关的最优成本一致。另两例未取得关闭预选的完整exact结果，不能声称已完成这两个真实输入的双向最优值对照。beam-1/beam-4的开关成本也一致；预选开销可能使小beam运行稍慢。

8项新增测试覆盖20种子的独立固定路径穷举、identity为零、估计下界、只读预选、所有identity优先且无重复、unknown回退、infeasible跳过、内部异常、缺失identity路径、严格不等号及非法下界。全量unittest 93项通过。
