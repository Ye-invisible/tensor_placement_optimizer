# 七个 PT2 输入案例报告

本报告对应 `examples/real_inputs/README.md` 收录的七个案例。计算图输入均为保存的 `.pt2`，YAML 文件用于指定 PT2 路径和硬件。路径均相对于项目根目录。

七项包含六个从模型算子样例重建的子图，以及一个用于 placement 实验的三阶段 TileLang block。前述“7 个真实来源样例”需要按此范围理解。导出采用缩小尺寸和合成权重。

| 案例 | 计算结构 | 用户输入 | 图输出 | 关注的 placement 行为 |
|---|---|---|---|---|
| minimax_dense_ffn | 合并 gate/up 投影 → clipped SwiGLU → down 投影 | x `[32,128]` | y `[32,128]` | 三阶段中间结果驻留、后续权重进入 inventory |
| residual_add_rmsnorm | residual add → RMSNorm | x、residual 均 `[32,128]` | out、new_residual 均 `[32,128]` | residual 同时作为后续输入和最终输出，分支活跃期 |
| mla_q_kv_a_projection | 合并 Q/KV-A 投影 → 三路 split | hidden `[32,128]` | q_latent、kv_latent、k_rope 均 `[32,32]` | 多输出 placement 组合、等价状态合并 |
| glm52_residual_norm | BF16 residual 边界 → FP32 RMS 计算 → 缩放 | x、residual 均 `[32,128]` | normalized、summed 均 `[32,128]` | dtype 转换、归约结果、双输出保留 |
| glm52_dense_ffn | gate/up 双投影 → SiLU 门控乘积 → down 投影 → residual add | x、residual 均 `[32,128]` | 输出 `[32,128]` | 并行分支、跨阶段 residual 保留、矩阵权重 placement |
| deepseek_compressor_projection | KV/gate 双投影 → BF16 → reshape | x `[128,128]` | KV、gate 均 `[4,32,128]` | 二维到三维的 placement 域变化、多输出 |
| tilelang_projection_norm_projection | projection_in → residual RMSNorm → projection_out | x、residual 均 `[128,512]` | output、new_residual 均 `[128,512]` | 三个 TileLang launch 的边界驻留及 baseline 对照 |

表中结构为逻辑计算阶段。XPU intake 的 operation/kernel 数和自动分段数量需要分别读取具体运行结果。用户输入均为 BF16，计算中存在 FP32 累加与转换。

## 文件与来源

| 案例 | PT2 文件 | 来源，位于 tilelang-samples 仓库 |
|---|---|---|
| minimax_dense_ffn | `examples/pt2_real_blocks/minimax_dense_ffn.pt2` | `samples/minimax_m3/dense_ffn/dense_ffn_tilelang.py` |
| residual_add_rmsnorm | `examples/pt2_real_blocks/residual_add_rmsnorm.pt2` | `samples/glm_mla/residual_add_rmsnorm/residual_add_rmsnorm.py` |
| mla_q_kv_a_projection | `examples/pt2_real_blocks/mla_q_kv_a_projection.pt2` | `samples/glm_mla/q_kv_a_projection/q_kv_a_projection.py` |
| glm52_residual_norm | `artifacts/deepseek_glm_inputs/glm52_residual_norm.pt2` | `samples/glm_5_2/transformer_block/kernels/residual_norm.py` |
| glm52_dense_ffn | `artifacts/deepseek_glm_inputs/glm52_dense_ffn.pt2` | `samples/glm_5_2/transformer_block/ffn.py` |
| deepseek_compressor_projection | `artifacts/deepseek_glm_inputs/deepseek_compressor_projection.pt2` | `samples/deepseek_v4/transformer_block/kernels/compressor_projection_prefill_block.py` |
| tilelang_projection_norm_projection | `artifacts/tilelang_projection_norm_projection.pt2` | suite 清单记录 `samples/placement_optimizer_blocks/projection_norm_projection.py` |

前三项由 `examples/export_real_blocks_pt2.py` 重建。GLM 5.2 和 DeepSeek 三项由 `examples/export_deepseek_glm_inputs.py` 导出。最后一项由 `examples/tilelang_projection_norm_projection.py` 导出。

## 验证记录与版本差异

GLM 5.2 和 DeepSeek 三项的 manifest 记录了两组随机输入及零输入的精确语义校验，并记录 XPU intake 通过。权重为 seed 42 的合成 BF16，来源仓库 revision 为 `1008353c3a284b94a0af263ffb86a7fb9a8c3c86`。TileLang/gem5 设备执行仍为 pending。DeepSeek 的对照表达式根据源码 GEMM 和 BF16 cast 独立转写。[原始记录](../artifacts/deepseek_glm_inputs/manifest.json)

TileLang suite 清单记录前三项等待重写 runner，projection_norm_projection 有既存 gem5
baseline。该 baseline 是固定 placement 下三段 compute launch 的记录；它不能用于比较
需要 reshard 的 placement 路径，因为每段 Sunsim 调用间会回到 host 预置。不同 placement
路径必须使用完整的 device-resident block runner，使每个 transition 作为 TileLang launch
计入。优化器输出的 XPU latency 使用 ns，二者应分别报告。[Suite 清单](../artifacts/tilelang-pt2-suite/tilelang_pt2_suite.json) [Baseline 记录](../artifacts/tilelang_projection_norm_projection.tilelang-baseline.json)

本次检查发现 MiniMax 存在版本差异。`examples/pt2_real_blocks/minimax_dense_ffn.pt2` 内嵌 metadata 将输出记录为 BF16，而当前导出代码和 `artifacts/tilelang-pt2-suite/` 清单记录 FP32。因此同名副本需要以具体文件路径和 hash 标识，执行时应检查实际 graph。其余前三项的输入/输出形状已核对 PT2 内嵌 metadata。本报告整理已有证据，未重新执行七项完整搜索或设备验证。

## 默认搜索方式

直接从项目根目录运行 PT2。

```bash
PYTHONPATH=src .venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
  artifacts/deepseek_glm_inputs/glm52_residual_norm.pt2 \
  --output /tmp/glm52_residual_norm.json
```

CLI 和该实验脚本默认启用 transition preselection 与 mapping baseline pruning，使用 full placement、exact DP 和自动分段。通用 DP API 的两项参数仍需显式配置。实验脚本默认有 120 秒 host timeout，较大案例可通过 `--host-timeout-seconds` 调整。

二维常规张量的完整域为 13 项：global DRAM 1 项、core0 RSRAM 1 项，以及
all-core RSRAM 的 11 项 TileLang placement（replicated、row/col shard、full
shard 和 `mesh_as_line`）。其中 `mesh_as_line` 当前由物理 domain 保留为独立
状态，但 XPU placed-block 公共 contract 尚不能编码它，真实 XPU 搜索会将其报告为
不可行，而不会把它错误当成 `full_shard(a, a)`。形状与容量约束会影响可行域。
全搜索遍历各张量完整可行域，剪枝依据转换下界和 mapping baseline 执行。
