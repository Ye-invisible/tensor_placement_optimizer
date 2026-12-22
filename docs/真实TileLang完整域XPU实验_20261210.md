# 真实 TileLang 完整 13-placement domain 实验（2026-12-10）

## 结论

本轮使用每个 rank-2 tensor 的完整 TileLang physical domain：DRAM 1 项、core0
RSRAM 1 项、all-core RSRAM 11 项，共 **13 项**。所有搜索均按 PT2 importer 的
`per-operation` kernel 切分，`exact` DP（`beam_width: null`），并启用
transition preselection 和 mapping-baseline pruning。

MLA Q/KV-A Projection 已完成真实 XPU 的完整域精确搜索：DRAM-only 基线为
1473 ns，完整域最优为 **875 ns**（-598 ns，**-40.6%**）。MiniMax Dense FFN 和
Projection/Norm/Projection 的完整域 exact 在 120 秒 host budget 内超时；它们是
真实的规模/接口压力结果，不应报告为已经得到 exact winner。

## 1. Mimic：完整域与 optimizer 适配

Mimic 保留完整 13-state domain，且只运行 exact（无 beam）。MLA 的全部 tensor domain
均为 13，搜索通过并固定计划 replay 通过：synthetic objective 为 96 ns、675 次 cost
query、651 次 bound pruning、383 次 mapping-baseline pruning。

| 案例 | kernel 数 | 完整域 mimic exact | 备注 |
|---|---:|---|---|
| MLA Q/KV-A Projection | 4 | passed + fixed-plan replay passed | 13-state 完整闭环 |
| MiniMax Dense FFN | 11 | 25 s timeout | 已完成 25,689 次 query，作为规模压力 |
| Projection/Norm/Projection | 18 | 25 s timeout | 已完成 25,338 次 query，含部分 tensor 受容量过滤为 7 states |

工件在 `artifacts/real_tilelang_full_domain_20261210/*.mimic.json`。这一步证明的是
optimizer 对真实 PT2 输入、完整 placement state 与 final-DRAM 约束的处理；mimic
cost 并不替代硬件结果。

## 2. XPU issue 与完成程度

现有跟踪中，#25 仍开放，#48 是 placement-transition lower-bound 接口需求：

本轮调用的本地冻结 XPU revision 是 `caba33d3f2877aa2973ad7a019222bf336925956`；
下述完成度是对该 revision 的调用方实测，不把 issue 中维护者的历史说明当成已完成验收。

- 已交付/可用：fixed-placement candidate frontier、部分 SUMMA member regions、identity
  K-shard custody 等，见 `docs/issues/xpu_issue_status_20261204.md`。
- 尚未闭环：改变分片范围的 reshard、storage-view alias、完整 geometry 覆盖；transition
  estimator 也会对需要真实 region assembly receipt 的 pair 返回 `unknown`，见
  `docs/issues/xpu_transition_preselection_issue.md`。

因此 preselection 是安全的辅助剪枝，不是完整 transition cost oracle：unknown 候选仍会
进入真实 `evaluate`，不会被错误剪掉。

## 3. 接口表达能力

完整 domain 被保留在 optimizer 中；XPU public placed-block contract 只能无歧义编码其中
11 项：DRAM、core0，以及 9 个非 `mesh_as_line` 的 all-core state。两个
`mesh_as_line` 不能被错误映射为 `full_shard(axis, axis)`，而是返回 infeasible。

对 MLA `hidden` 的 11 个 all-core placement（包含两个 `mesh_as_line`）执行 121 个
source/target transition 探测，得到：15 supported、66 unknown、40 infeasible
(`mesh_as_line`)。详情见
`artifacts/real_tilelang_full_domain_20261210/mla_hidden_transition_capability.json`。

本轮修复了 XPU provider 的 reverse decode：XPU 返回一个可编码 placement 时，解码过程
现在会跳过完整 domain 中不可编码的 `mesh_as_line` 项，而不是抛异常终止搜索。该改动没有
扩大 XPU contract 的表达能力，也没有混淆两种 TileLang placement。单元测试验证完整 13
state domain 仍可正确 decode XPU 返回值。

## 4. 真实 XPU 完整域结果

| 案例 | DRAM-only | full-domain exact | 结果 |
|---|---:|---:|---|
| MLA Q/KV-A Projection | 1473 ns | **875 ns** | 完成，-40.6% |
| MiniMax Dense FFN | 4815 ns | timeout at 120 s | 完成前 5/11 kernels |
| Projection/Norm/Projection | 58769 ns | timeout at 120 s | 完成前 4/18 kernels |

MLA 的 full-domain 运行记录 300 个 input combinations、215 次真实 XPU cost query、189
个 infeasible query、61 次 bound pruning、5 次 mapping-baseline pruning，以及 68 个
transition-infeasible 与 184 个 transition-unknown。最终 winner 为 875 ns；这表示
完整域中的无法表达/无法执行候选均被保留为失败分支，而非从 domain 静默删除。

三个 JSON 分别为：

- `mla_q_kv_a_projection.xpu.full.json`
- `minimax_dense_ffn.xpu.full.json`
- `projection_norm_projection.xpu.full.json`

均位于 `artifacts/real_tilelang_full_domain_20261210/`。为避免 beam，两个长案例使用
已验证可行路径的 latency 作为 exact upper bound；这是 DP 的安全 bound pruning，不改变
候选域，也不是近似搜索。
