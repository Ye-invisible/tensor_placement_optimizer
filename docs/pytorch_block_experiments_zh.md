# Placement Optimizer 的 PyTorch Block 实验设计

## 实验目标

测试对象不是单个 kernel 的最快 placement，而是固定 PyTorch block 在以下候选中的
端到端最小 latency：whole-program mapping、自动 segment、逐 kernel placement DP。
所有路径必须包含入口准备、中间 handoff/conversion 和最终 DRAM 输出成本。

实现位于 `examples/pytorch_placement_blocks.py`。四个 block 只使用当前 XPU backend
已验证的 BF16 Linear、GELU/SiLU/ReLU 和 Mul，避免把“算子未支持”误判成 placement
optimizer 的失败。

| Block | Kernel 图 | 主要验证点 |
|---|---|---|
| `linear_chain` | Linear -> GELU -> Linear | 最小控制组；切分成本是否会抵消 resident placement 收益 |
| `gated_ffn` | 两个 Linear 分支 -> SiLU/Mul -> Linear | 分支汇合、多 live tensor、`mul` 边界选择 |
| `width_changing_chain` | 32->128->64->32，穿插 ReLU/GELU | 不同 shape 下是否应在 block 中途切换 placement |
| `shared_activation_fanout` | Linear/ReLU 后被两个 Linear 消费 | 一次转换能否被两个 consumer 复用；live-state 是否正确 |

## 实验矩阵

每个 block 至少运行三种 batch：`M=1`、`M=32`、`M=128`。第一轮固定 feature
shape，区分小 batch 的 core0 倾向和大 batch 的 batch-shard 倾向；第二轮再对 expansion
ratio 做 `1x/2x/4x` sweep。动态 shape 尚未进入当前 PT2 请求，因此每个 shape 单独 export。

每个 case 记录：

1. whole-program 每个 mapping candidate 的 latency；
2. 自动 cut 的位置、接受/拒绝原因与 segmented winner；
3. kernel-cut DP 的逐 kernel 输入/输出 placement、conversion、latency；
4. expanded、infeasible、merged、peak labels 和 cache hit；
5. winner 的端到端 latency，以及相对 whole-program 和 local-greedy 的差值。

正确性要求包括 eager 与 reload 后 PT2 输出一致、每个候选最终输出满足 DRAM ABI、
producer custody 与 consumer placement 对得上，以及 fanout 中 shared tensor 在两个消费者
完成前不能被错误释放。

## 判定标准

`linear_chain` 用来校验基线：当前 tiny case 中 whole-program 比切分方案快是合理结果，
不应强求 DP 获胜。真正有区分度的结果是：optimizer 的选择等于所有已评估可行路径的
显式最小值，并且在 width-changing 或 fanout case 中能找到 local-greedy 未找到的更优
组合。若所有 block 都选择同一 uniform placement，应先检查候选空间和 conversion cost
是否真的生效，而不是直接扩大模型。

运行纯 PyTorch/export 校验：

```bash
cd /home/yesimeng/tensor_placement_optimizer
PYTHONPATH=src:. python -m unittest tests.test_pytorch_placement_blocks -v
```
