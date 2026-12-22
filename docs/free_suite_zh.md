# 自由边界搜索实验 2026-12-22

运行 `bash scripts/run_free_suite.sh`。七个缩小尺寸、合成权重的 PT2 输入见 [案例清单](real_input_cases_report_zh.md)。采用 XPU A4E 模拟、逐操作分段、完整放置域、输入自由预放和输出保留。开启转换预选和映射基线剪枝，关闭两处 beam。固定策略完整回放成功时提供上界。每例搜索限时 120 秒。

| 案例 | 固定策略上界 ns | 搜索模拟时延 ns 或退出原因 |
|---|---:|---|
| deepseek_compressor_projection | — | no feasible physical transition for 'kernel_2': kernel_2: K-sharded placement requires compatible M/K and K/N member regions |
| glm52_dense_ffn | — | no feasible physical transition for 'kernel_2': kernel_2: K-sharded placement requires compatible M/K and K/N member regions |
| glm52_residual_norm | 1854 | 1854 |
| minimax_dense_ffn | 1504 | physical search exceeded host time budget |
| mla_q_kv_a_projection | 316 | 316 |
| residual_add_rmsnorm | 1234 | 1234 |
| tilelang_projection_norm_projection | — | no feasible physical transition for 'kernel_17': kernel_17: placed matrix requires an ordinary complete two-input contraction |

三例完成，均与固定策略持平。映射基线剪枝具有启发性，无法保证全局最优。失败信息仅反映当前搜索和后端能力。原始数据在 `artifacts/free_suite.v0yFoC`，其中三个无上界案例取自同轮无上界运行 `artifacts/free_suite.e8rZci`。

## ArchLab 2.7.2 兼容性重跑

运行 `bash scripts/run_arch_free.sh`。两个 BF16 案例的自动切分结果在 `artifacts/arch_free.YR7QIP`，其余结果目录为 `artifacts/arch_free.ihCTIT`。所有案例均使用自由输入输出、转换预选和映射基线剪枝，关闭两处 beam。未传外部上界。模拟时延包含估算。

| 案例 | 切分 | ns |
|---|---|---|
| deepseek_compressor_projection | automatic | 3411 |
| glm52_dense_ffn | automatic | 4291 |
| glm52_residual_norm | automatic | 1730 |
| minimax_dense_ffn | automatic | 1624 |
| mla_q_kv_a_projection | automatic | 315 |
| residual_add_rmsnorm | automatic | 1033 |
| tilelang_projection_norm_projection | automatic | 36420 |

GLM52 Dense FFN 与 DeepSeek 使用 arch_retry 的 BF16 矩阵变体，原图 FP32 矩阵输入超出 Dense 支持范围。按 PT2 示例输入与原图对比，最大绝对误差分别为 0.015625 和 0.000244140625。TileLang 使用 arch_exact7/tile.py 从末段矩阵描述中分离透传值。MiniMax 采用自动切分。此表不能直接用于计算相对上一轮的加速比。
