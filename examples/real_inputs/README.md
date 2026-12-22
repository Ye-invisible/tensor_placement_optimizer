# 真实输入样例目录

七个案例的结构、形状、来源与验证状态见 [案例报告](../../docs/real_input_cases_report_zh.md)。

默认运行开启 transition preselection 与 mapping baseline pruning，使用完整 placement 域、exact DP、自动分段。二维张量通常有 11 个 placement（DRAM 1、core0 RSRAM 1、all-core RSRAM 9）；其他 rank 或容量约束会改变数量。trans 指 estimate_transition 转换下界预选。

真实模型子图使用缩小尺寸和合成权重。GLM/DeepSeek 的来源、输入形状、校验结果见 `artifacts/deepseek_glm_inputs/manifest.json`，设备验证仍 pending。前三个重建 TileLang block 的来源见 `examples/real_workload_experiment_matrix.yaml`。

| 样例 | PT2 | 请求 |
|---|---|---|
| mla_q_kv_a_projection | `examples/pt2_real_blocks/mla_q_kv_a_projection.pt2` | `examples/real_inputs/mla_q_kv_a_projection.yaml` |
| minimax_dense_ffn | `examples/pt2_real_blocks/minimax_dense_ffn.pt2` | `examples/real_inputs/minimax_dense_ffn.yaml` |
| residual_add_rmsnorm | `examples/pt2_real_blocks/residual_add_rmsnorm.pt2` | `examples/real_inputs/residual_add_rmsnorm.yaml` |
| deepseek_compressor_projection | `artifacts/deepseek_glm_inputs/deepseek_compressor_projection.pt2` | `examples/real_inputs/deepseek_compressor_projection.yaml` |
| glm52_residual_norm | `artifacts/deepseek_glm_inputs/glm52_residual_norm.pt2` | `examples/real_inputs/glm52_residual_norm.yaml` |
| glm52_dense_ffn | `artifacts/deepseek_glm_inputs/glm52_dense_ffn.pt2` | `examples/real_inputs/glm52_dense_ffn.yaml` |
| tilelang_projection_norm_projection | `artifacts/tilelang_projection_norm_projection.pt2` | `examples/real_inputs/tilelang_projection_norm_projection.yaml` |

`artifacts/tilelang-pt2-suite/` 保存同名 TileLang suite 导出版本，验证记录见该目录的 `tilelang_pt2_suite.json`。`artifacts/xpu_trial_83f659d1f/cli_inputs/` 是历史实验输入副本。

`tiny_dense_ffn`、`tiny_linear_chain`、`gated_ffn`、`allcore_pointwise_chain` 为功能验证输入。

从项目根目录运行

```bash
PYTHONPATH=src .venv-pt2/bin/python -m tensor_placement_optimizer.cli examples/real_inputs/glm52_residual_norm.yaml --output /tmp/result.json
```

关闭预选实验时同时传入 `--no-transition-preselection --no-mapping-baseline-pruning`。显式 `--beam-width` 使用近似搜索。
