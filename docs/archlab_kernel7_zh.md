# ArchLab 2.7.2 A4E 逐 kernel 全图搜索

采用 full 域、Beam 4、首次输入免费预放置、输出保留，包含段间转换。各路径都有计时缺口，时延仅作估算。原始 DeepSeek 和 GLM52 FFN 在 kernel_2 未找到可行转换，另列 BF16 变体。TileLang 默认在 kernel_17 失败，使用 [透传处理](../artifacts/kernel7/tile.py) 将 to_2 交给 DP 保留，最终输出含 matmul_1 和 to_2。[批跑脚本](../artifacts/kernel7/run.sh) 不含该补跑。


## [BF16_deepseek_compressor_projection](../artifacts/kernel7/BF16_deepseek_compressor_projection.json) · 4308 ns

|段|输出及位置|ns|计时缺口|
|---|---|---:|---|
| kernel_0 | matmul all_cores | 257 | layout_service_only |
| kernel_1 | to core0 | 1143 | layout_service_only |
| kernel_2 | to_1 core0 | 554 | 完整 |
| kernel_3 | matmul_1 all_cores | 257 | layout_service_only |
| kernel_4 | to_2 core0 | 1143 | layout_service_only |
| kernel_5 | to_3 core0 | 554 | 完整 |
| kernel_6 | reshape core0 | 200 | 完整 |
| kernel_7 | reshape_1 core0 | 200 | 完整 |

## [BF16_glm52_dense_ffn](../artifacts/kernel7/BF16_glm52_dense_ffn.json) · 4683 ns

|段|输出及位置|ns|计时缺口|
|---|---|---:|---|
| kernel_0 | matmul all_cores | 175 | layout_service_only |
| kernel_1 | to core0 | 654 | layout_service_only |
| kernel_2 | matmul_1 all_cores | 175 | layout_service_only |
| kernel_3 | to_1 core0 | 654 | layout_service_only |
| kernel_4 | sigmoid core0 | 257 | rate_estimate |
| kernel_5 | mul core0 | 300 | rate_estimate |
| kernel_6 | mul_1 core0 | 300 | rate_estimate |
| kernel_7 | to_2 core0 | 288 | 完整 |
| kernel_8 | matmul_2 all_cores | 666 | layout_service_only |
| kernel_9 | to_3 core0 | 444 | layout_service_only |
| kernel_10 | to_4 core0 | 155 | 完整 |
| kernel_11 | to_5 core0 | 155 | 完整 |
| kernel_12 | to_6 core0 | 155 | 完整 |
| kernel_13 | add core0 | 150 | rate_estimate |
| kernel_14 | to_7 core0 | 155 | 完整 |

## [glm52_residual_norm](../artifacts/kernel7/glm52_residual_norm.json) · 1854 ns

|段|输出及位置|ns|计时缺口|
|---|---|---:|---|
| kernel_0 | to core0 | 155 | 完整 |
| kernel_1 | to_1 core0 | 155 | 完整 |
| kernel_2 | add core0 | 150 | rate_estimate |
| kernel_3 | to_2 core0 | 155 | 完整 |
| kernel_4 | to_3 core0 | 155 | 完整 |
| kernel_5 | square core0 | 100 | rate_estimate |
| kernel_6 | mean core0 | 52 | rate_estimate |
| kernel_7 | add_1 core0 | 4 | rate_estimate |
| kernel_8 | rsqrt core0 | 4 | rate_estimate |
| kernel_9 | to_4 core0 | 155 | 完整 |
| kernel_10 | mul core0 | 150 | rate_estimate |
| kernel_11 | to_5 core0 | 155 | 完整 |
| kernel_12 | to_6 core0 | 155 | 完整 |
| kernel_13 | to_7 core0 | 4 | rate_estimate |
| kernel_14 | mul_1 core0 | 150 | rate_estimate |
| kernel_15 | to_8 core0 | 155 | 完整 |

## [minimax_dense_ffn](../artifacts/kernel7/minimax_dense_ffn.json) · 1513 ns

|段|输出及位置|ns|计时缺口|
|---|---|---:|---|
| kernel_0 | matmul all_cores | 175 | layout_service_only |
| kernel_1 | getitem core0 | 416 | layout_service_only |
| kernel_2 | getitem_1 core0 | 50 | layout_service_only |
| kernel_3 | clamp core0 | 50 | rate_estimate |
| kernel_4 | clamp_1 core0 | 50 | rate_estimate |
| kernel_5 | add core0 | 50 | rate_estimate |
| kernel_6 | mul core0 | 75 | rate_estimate |
| kernel_7 | mul_1 core0 | 50 | rate_estimate |
| kernel_8 | sigmoid core0 | 50 | rate_estimate |
| kernel_9 | mul_2 core0 | 75 | rate_estimate |
| kernel_10 | matmul_1 all_cores | 472 | layout_service_only |

## [mla_q_kv_a_projection](../artifacts/kernel7/mla_q_kv_a_projection.json) · 409 ns

|段|输出及位置|ns|计时缺口|
|---|---|---:|---|
| kernel_0 | matmul all_cores | 229 | layout_service_only |
| kernel_1 | getitem core0 | 154 | layout_service_only |
| kernel_2 | getitem_1 core0 | 13 | layout_service_only |
| kernel_3 | getitem_2 core0 | 13 | layout_service_only |

## [residual_add_rmsnorm](../artifacts/kernel7/residual_add_rmsnorm.json) · 1234 ns

|段|输出及位置|ns|计时缺口|
|---|---|---:|---|
| kernel_0 | to core0 | 155 | 完整 |
| kernel_1 | to_1 core0 | 155 | 完整 |
| kernel_2 | add core0 | 150 | rate_estimate |
| kernel_3 | square core0 | 100 | rate_estimate |
| kernel_4 | mean core0 | 52 | rate_estimate |
| kernel_5 | add_1 core0 | 4 | rate_estimate |
| kernel_6 | rsqrt core0 | 4 | rate_estimate |
| kernel_7 | mul core0 | 150 | rate_estimate |
| kernel_8 | to_2 core0 | 4 | rate_estimate |
| kernel_9 | mul_1 core0 | 150 | rate_estimate |
| kernel_10 | to_3 core0 | 155 | 完整 |
| kernel_11 | to_4 core0 | 155 | 完整 |

## [tile_strip](../artifacts/kernel7/tile_strip.json) · 35018 ns

|段|输出及位置|ns|计时缺口|
|---|---|---:|---|
| kernel_0 | matmul global | 3963 | layout_service_only |
| kernel_1 | to core0 | 2504 | 完整 |
| kernel_2 | to_1 core0 | 2138 | 完整 |
| kernel_3 | add core0 | 2400 | rate_estimate |
| kernel_4 | to_2 core0 | 2146 | 完整 |
| kernel_5 | to_3 core0 | 2138 | 完整 |
| kernel_6 | square core0 | 1600 | rate_estimate |
| kernel_7 | mean core0 | 802 | rate_estimate |
| kernel_8 | add_1 core0 | 4 | rate_estimate |
| kernel_9 | rsqrt core0 | 21 | 完整 |
| kernel_10 | to_4 core0 | 2138 | 完整 |
| kernel_11 | mul core0 | 2400 | rate_estimate |
| kernel_12 | to_5 core0 | 2146 | 完整 |
| kernel_13 | to_6 core0 | 2138 | 完整 |
| kernel_14 | to_7 core0 | 19 | 完整 |
| kernel_15 | mul_1 core0 | 2400 | rate_estimate |
| kernel_16 | to_8 core0 | 2146 | 完整 |
| kernel_17 | matmul_1 all_cores | 3915 | layout_service_only |
