# GLM 与 mHC 子图排障记录

2026-12-18，A4E，32 tokens，隐藏维度 128，合成权重。下文路径相对仓库根。

## 计数口径

per-operation 把导入后的每个操作作为一个 DP 阶段。kernel 数量不能用于推断 TileLang 融合后的设备启动次数。

* GLM 共 29 个阶段，包括 15 个 to、4 个乘、3 个加、3 个矩阵乘和各一次 square、mean、rsqrt、sigmoid。
* mHC 修复后共 222 个阶段。Sinkhorn 展开 20 轮，每轮有两次归约、两次加法、两次除法和两次转置，共 160 个阶段。转置让列归约也能走后端支持的末轴求和。其余 62 个阶段覆盖投影、门控、FFN 和残差混合等。保留了全部迭代。

## 故障和处理

1. 原始 FP32 投影在两个案例中各测试 169 对输入布局，均无可行解。最后几条 K-sharded 诊断只覆盖部分布局。相同尺寸 DRAM 对照中 BF16 输入与权重可以执行。原始证据在 artifacts/branch_exact32。
2. GLM 末层 kernel_28 的 Cast 在 DRAM 和 core0 输入下自然输出均为 core0 RSRAM。gather 要求 DRAM，适配层只过滤自然输出，没有自动插入写回。分布式 Cast 另有同 dtype 限制。改用 retain，结果不含终端写回成本。原失败记录见 artifacts/branch_bf16/core/glm.log。
3. 初版 BF16 mHC 只改了投影，kernel_206 的 FFN 仍调用 FP32 参考路径。修正 gate、up、down 后，Post 的 FP32 bmm 也触发 Dense 限制，见 artifacts/branch_bf16_v2/core/deepseek.log。最终版用 FP32 广播乘和沿四路输入流归约实现 Post，保留混合权重精度，代价模型包含展开的中间张量。
4. BF16 输入与输出舍入改变了参考结果。种子 0、1 和零输入中，GLM 最大绝对差 0.00048828125，mHC 为 0.0078125。导出前后及重新加载与 BF16 eager 精确一致。详见 artifacts/branch_bf16_v3/32/manifest.json。未进行设备数值或 gem5 验证。

## 运行结果

所有成功路径均为 preplaced、retain、transition preselection、mapping baseline pruning，beam 4 只用于取得上界。主搜索没有 beam 宽度限制。脚本把映射剪枝标为 heuristic，不保证全局最优。预测延迟单位为 ns，不等于优化器运行耗时。

|案例|布局域|完成阶段|beam 上界|主搜索|结果 JSON|
|---|---|---:|---:|---:|---|
|GLM|full|29/29|6207|6159|artifacts/branch_bf16/full_retain/glm.json|
|mHC|DRAM + core0|222/222|17722|17722|artifacts/branch_bf16_v3/core/deepseek.json|

## 复现

```bash
export PYTHONPATH=src
.venv-pt2/bin/python examples/export_branch_blocks.py --bf16-matmul --rows 32
for name in glm52_residual_dense_ffn_residual deepseek_v4_mhc_ffn_post; do
  .venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
    artifacts/branch_bf16_v3/32/$name.pt2 --segmentation per-operation \
    --placement-set full --output-policy retain --initial-input-policy preplaced \
    --transition-preselection --mapping-baseline-pruning --incumbent-beam-width 4 \
    --host-timeout-seconds 86400 --output artifacts/branch_bf16_v3/$name.replay.json
done
```

将 full 改为 core0 可复现受限域。原始 gather 故障仍保留用于回归。

## auto 分段对照

将复现命令中的 per-operation 换成 auto，保留 retain。XPU 推荐切点把 GLM 在 to_12 后分成 25 + 4 个操作，跨段值为 to_12 和 to_9。mHC 在 to_6 后分成 208 + 14 个操作，跨段值为 div_40、sigmoid_1 和 to_6。两者均只产生两个 DP 阶段，设备实际启动次数未测量。

GLM 全域与 core0 均为 5785 ns，mHC core0 为 17376 ns。结果目录为 artifacts/branch_bf16_v3/auto_full 和 auto_core。

## GLM-5.2 第 0 层完整 prefill

运行 PYTHONPATH=src .venv-pt2/bin/python examples/export_glm52_block.py 生成 artifacts/glm52_rank/layer0.pt2。保留原 artifacts/glm52_block/layer0.pt2 作为 stable argsort 导入失败对照。

32 个 token 下逐行比较分数，名次等于更高分个数加同分且位置更早的个数。对负名次执行 TopK，按同一名次构造选择矩阵读取缓存。动态索引、缓存及输出在两组随机输入和零输入下与整层参考完全一致。每行两两比较需要平方级空间，仅用于短序列接入验证，不用于估算原排序性能。

auto 成功导入并分成 33 段。full 和 core0 的 beam 上界搜索均在 segment_2 中断。独立 core0 探针发现该段 einsum 的 FP32 Dense 不受支持。segment_15、20 另有单核容量限制。check.log 属于独立段探针，不能替代端到端搜索。原始记录见 artifacts/glm52_rank 下 full.log、core.log、check.log、manifest.json。
