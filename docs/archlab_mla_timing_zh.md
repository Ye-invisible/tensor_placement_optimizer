# ArchLab 2.7.2 在融合边界改变矩阵候选集，导致 MLA 时延不可直接比较

2026-12-18 · A4E · 建议优先级高，阻断对外发布相关加速比 · 已复现，尚未修复

**建议暂缓用现有七组结果证明融合或 Core0 的性能优势。** MLA 的 315 ns 与 1583 ns 来自不同的矩阵实现和计时覆盖范围。固定实现后，两次对照中增加三个 getitem 都使模拟时延增加 37.5 ns。当前数据无法推算真实硬件上的融合收益。

## 1. 交叉实验

使用 [MLA 请求](../examples/real_inputs/mla_q_kv_a_projection.yaml)，hidden 形状为 [32, 128]。两路将 hidden 和 p_weight 预放在 Core0 RSRAM，矩阵计算都映射到 cluster_r0c0，保留自然输出。自动切分段包含 Matmul 和三个 getitem，逐算子切分只取第一个 Matmul。表内为取整前的 ns，点击数值可查看原始 metrics。

| 矩阵实现 | 独立 Matmul | 含三个 getitem 的融合段 | 同实现增量 |
|---|---:|---:|---:|
| KN_SLOTTED | [276.5625](../evidence/mla_timing/kernel_0swapmla.json) | [314.0625](../evidence/mla_timing/segment_0mla.json) | +37.5 |
| KN_ODMA | [1582.8125](../evidence/mla_timing/kernel_0mla.json) | [1620.3125](../evidence/mla_timing/segment_0swapmla.json) | +37.5 |

原搜索选中左下与右上两格。固定图形时切换实现，差值均为 1306.25 ns。只有左下格满足后端完整计时标记。两个图的输出契约有差异，评估端到端融合收益还需要将拆分后的三个 getitem 和段间转换计入对照。

## 2. 哪部分时间变了

四次运行的 Tensor 指令活动时间均为 76.5625 ns。差异集中在矩阵数据准备。以下是 timing_coverage 的资源活动时间，各项不保证串行，不能直接相加还原总时延。

| 项目 | 活动时间 | 后端证据 |
|---|---:|---|
| SLOTTED 矩阵转换 | 150 ns | vector 上的 layout_service_only，指令调度未绑定，启动成本未确定 |
| ODMA 搬运 | 1456.25 ns | odma0 和 odma1 的 memory_service，使用 blocked-transpose 参考模型，缺少对应同布局实测 |
| 两个融合段的三个 getitem | 合计 37.5 ns | tensor_reindex.structural 缺少获批计时表项，按速率估算 |

因此，不能将差额解释成漏算了整次 Matmul，也不能把差额当作统一修正值。ODMA 的完整标记只描述模拟器的计算计时覆盖范围。即使强制 ODMA，融合段仍因 getitem 被标记为 estimate_only。

## 3. 从候选生成到 DP 的因果链

1. ArchLab 源码 `archlab/application/placed_block_candidates.py:51` 的 matrix_method_candidates 仅给单个 contraction 枚举矩阵方法。多操作段直接返回 `(None,)`，由默认策略选中 SLOTTED。独立段检查 11 个候选，4 个成功，1 个计时完整。融合段只有一个默认候选，完整数为零。
2. 同文件第 132–159 行的 _rank 和 candidate_frontier 在相同状态下先比较完整性，再比较时延。独立段选中较慢的 ODMA。融合段没有完整候选，仍返回 estimate_only。此处保留估算结果有助于可行性分析。
3. [优化器适配层](../src/tensor_placement_optimizer/backends/xpu/placed_block.py#L261) 保留 metrics，同时将成功结果标为可行并对时延向上取整。跨段比较时完整性没有形成同等约束。低估算值可能改变路径排序和剪枝。尚未证明七组路径都会翻转。

## 4. 七组历史结果复核

逐段读取[原报告](archlab_7_winners_zh.md)对应 JSON 的 decisions[].metrics.xpu_metrics.compute_timing_complete。共 30 段，21 段计时不完整，7 条路径均受影响。L 表示 layout_service_only，R 表示 rate_estimate。段号从 0 开始。

| 历史路径 | 总时延 ns | 不完整段 / 总段 | 段号与缺口 |
|---|---:|---:|---|
| [MLA](../artifacts/arch_auto7/mla_q_kv_a_projection.json) | 315 | 1/1 | 0 L |
| [MiniMax FFN](../artifacts/arch_auto7/minimax_dense_ffn.json) | 1624 | 2/2 | 0 L+R，1 L |
| [GLM52 Residual Norm](../artifacts/arch_auto7/glm52_residual_norm.json) | 1730 | 1/1 | 0 R |
| [Residual Add RMSNorm](../artifacts/arch_auto7/residual_add_rmsnorm.json) | 1033 | 1/1 | 0 R |
| [BF16 DeepSeek](../artifacts/arch_night/BF16_deepseek_compressor_projection_full.json) | 4308 | 4/8 | 0、1、3、4 L |
| [BF16 GLM52 FFN](../artifacts/arch_night/BF16_glm52_dense_ffn_full.json) | 4683 | 10/15 | 0–3、8、9 L，4–6、13 R |
| [Projection Norm Projection](../artifacts/arch_night/strip.json) | 36420 | 2/2 | 0 L+R，1 L |

以上复核只覆盖已选路径。两个归一化案例仅有速率估算缺口。只有 MLA 在本报告中做了实现交叉实验，其他案例需要分别定位。历史路径仍可用于分析边界放置和后端支持范围。

## 5. 复现步骤与修复验收

以 [独立段审计脚本](../scripts/audit_archlab_blocks.py) 为入口，在 ArchLab 2.7.2 环境分别取 segment_0 和 kernel_0，仅保留 C 组。先按原策略运行，再在独立进程中临时替换 archlab.application.placed_block 模块引用的 matrix_method_candidates。独立段返回 `(None,)`，融合段返回 `("GENERIC_BF16_KMAJOR_DENSE_KN_ODMA:tensor",)`。均在 evaluate_fixed_inputs 前替换。保存 thaw(result.metrics)，检查 compute_mapping、candidates、rankable_count、ranking_basis 和 timing_coverage。无需修改后端源码。

建议按以下条件验收修复。

- **候选生成**。对包含一个 contraction 和三个 getitem 的本例，能评估兼容的 ODMA 和 SLOTTED，记录不兼容原因，保留显式指定实现的约束。
- **计时覆盖**。分别报告矩阵转换和 getitem 的缺口。补齐或校准对应计时前，继续保留估算标记。验证增加 getitem 不会静默改变矩阵实现的计时依据。
- **优化器**。正式排名只接受全路径完整计时。估算路径独立展示，禁止用其上界剪掉完整路径。若没有完整路径，显式报告缺少可比较结果，并区分物理不可行与计时缺失。
- **回归**。重跑四格对照及七组搜索，记录各段实现、计时来源和路径变化。统一输入、最终输出及搬运口径后再发布加速比。

## 6. 补充核查：实现定义、流量与返回值

A4E 的 `examples/implementations/A4E_GENERIC_DENSE_POINTWISE_V1.yaml` 定义两者都用 BF16 TMM，权重从 RSRAM 准备到 WSRAM，目标布局 K-major。SLOTTED 继承 runtime_kn_core0 的 matrix_kn_to_k_major_vector，并指定 ASRAM、WSRAM 的 ping slot。ODMA 指定 matrix_kn_to_k_major_dma。SLOTTED 这个名字描述槽位分配，本例的向量转换来自继承的配方。

两份独立 Matmul 原始记录均读 90,112 B、写 63,488 B，其中 ASRAM 写 8,192 B、WSRAM 写 24,576 B。两者都使用 ODMA。preplaced 免除外部输入初始化，两次运行配置相同。

| resource_occupancy 中的 busy_capacity_ns | SLOTTED | ODMA |
|---|---:|---:|
| engine:odma0 | 37.5 | 37.5 |
| engine:odma1 | 12.5 | 1437.5 |
| vector 与 engine:vlsu | 各 150 | 未列活动 |
| engine:transform | 未列活动 | 1425 |
| tensor | 76.5625 | 76.5625 |

按 640 MHz 换算，24,576 B 分成 12 组，每 2048 B 计 76 周期，12 × 76 ÷ 0.64 = 1425 ns。再计 20 周期提交与同步，共 1456.25 ns，与 memory_service 一致。资源可能同时忙碌，不能重复加总。该算式解释模拟器数值，未验证硬件上的相对快慢。

### 为什么接口返回 1582.8125 ns

在同一可保留状态内，排序键为 `(compute_timing_complete is not True, latency_ns)`。自然输出时按状态签名、保留输入和输出签名分组，固定输出时归入固定输出组。ODMA 的 (0, 1582.8125) 排在 SLOTTED 的 (1, 276.5625) 之前。只有组内没有完整候选时，才按估算时延返回最低值。这个偏好由后端实施，DP 能查看诊断记录，但不能直接选择已淘汰的实现。即使关闭 Beam，也无法恢复这些实现。若以后增加纯时延策略，应单列实验并保留默认策略作为对照。
