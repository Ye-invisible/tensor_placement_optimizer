# ArchLab 2.7.2 · A4E 七组 PT2 放置实验

原始自动切分首次通过 4/7。将透传输出留给 DP 后，原始模型覆盖达到 5/7。另两个案例仅在更改 Matmul 精度后得到可行路径。下文按同一模型版本内记录到的最低模拟时延选择 winner。仅比较 arch_auto7 和 arch_night，不混入旧 XPU 实验。

## 1. 选样与最终 winner

选择仓库 real_inputs 的全部七个算子子图，覆盖投影、多输出、门控分支、残差归一化与长生命周期张量。它们不能代表整模型吞吐。表内均为 full 域，允许全局 DRAM、Core0 与全核 RSRAM。输入首次使用时免费预放置，输出允许保留，未计外部初始化和最终统一回写。
| 原始请求 | 输入 | 版本 | 切分 | Beam | 段数 | 时延 ns |
| --- | --- | --- | --- | --- | --- | --- |
| [glm52_residual_norm](../examples/real_inputs/glm52_residual_norm.yaml) | residual[32, 128], x[32, 128] | 原始 | 自动 | 1 | 1 | 1730 |
| [minimax_dense_ffn](../examples/real_inputs/minimax_dense_ffn.yaml) | x[32, 128] | 原始 | 自动 | 1 | 2 | 1624 |
| [mla_q_kv_a_projection](../examples/real_inputs/mla_q_kv_a_projection.yaml) | hidden[32, 128] | 原始 | 自动 | 1 | 1 | 315 |
| [residual_add_rmsnorm](../examples/real_inputs/residual_add_rmsnorm.yaml) | residual[32, 128], x[32, 128] | 原始 | 自动 | 1 | 1 | 1033 |
| [deepseek_compressor_projection](../examples/real_inputs/deepseek_compressor_projection.yaml) | x[128, 128] | BF16 变体 | 逐算子 | 4 | 8 | 4308 |
| [glm52_dense_ffn](../examples/real_inputs/glm52_dense_ffn.yaml) | residual[32, 128], x[32, 128] | BF16 变体 | 逐算子 | 4 | 15 | 4683 |
| [tilelang_projection_norm_projection](../examples/real_inputs/tilelang_projection_norm_projection.yaml) | residual[128, 512], x[128, 512] | 原始 | 透传分离 | 1 | 2 | 36420 |

## 2. 搜索规模与剪枝

统计每个固定切法的一次放置搜索，不含插板搜索。组合是实际枚举的输入组合，查询是完整 cost_queries。差值是未进入完整查询的数量，不能全算作 Filter。不可行是查询计数，可行是返回结果数。合并、Beam 丢弃和上界剪枝以状态或候选为单位，不能相加当作查询节省量。原始失败运行未保存完整统计，均不补零。

| 运行记录 | 组合 | 查询 | 差值 | 不可行 | 可行 | 合并 | Beam 丢弃 | 峰值标签 | 上界剪枝 | 约束剪枝 | 时延 ns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [glm52_residual_norm](../artifacts/arch_auto7/glm52_residual_norm.json) | 726 | 726 | 0 | 718 | 8 | 5 | 0 | 1 | 2 | 0 | 1730 |
| [minimax_dense_ffn](../artifacts/arch_auto7/minimax_dense_ffn.json) | 242 | 242 | 0 | 227 | 15 | 4 | 5 | 1 | 4 | 0 | 1624 |
| [mla_q_kv_a_projection](../artifacts/arch_auto7/mla_q_kv_a_projection.json) | 121 | 121 | 0 | 117 | 4 | 2 | 0 | 1 | 1 | 0 | 315 |
| [residual_add_rmsnorm](../artifacts/arch_auto7/residual_add_rmsnorm.json) | 726 | 726 | 0 | 718 | 8 | 5 | 0 | 1 | 2 | 0 | 1033 |
| [BF16_deepseek_compressor_projection_core0](../artifacts/arch_night/BF16_deepseek_compressor_projection_core0.json) | 28 | 24 | 4 | 8 | 16 | 5 | 0 | 2 | 0 | 0 | 7154 |
| [BF16_deepseek_compressor_projection_full](../artifacts/arch_night/BF16_deepseek_compressor_projection_full.json) | 770 | 639 | 131 | 571 | 70 | 34 | 16 | 4 | 0 | 0 | 4308 |
| [BF16_glm52_dense_ffn_core0](../artifacts/arch_night/BF16_glm52_dense_ffn_core0.json) | 48 | 45 | 3 | 20 | 25 | 8 | 0 | 2 | 0 | 0 | 14908 |
| [BF16_glm52_dense_ffn_full](../artifacts/arch_night/BF16_glm52_dense_ffn_full.json) | 1925 | 1811 | 114 | 1641 | 172 | 88 | 46 | 4 | 33 | 0 | 4683 |
| [strip](../artifacts/arch_night/strip.json) | 8107 | 8093 | 14 | 8086 | 7 | 1 | 4 | 1 | 0 | 14 | 36420 |
| [whole](../artifacts/arch_night/whole.json) | 32 | 2 | 30 | 1 | 1 | 0 | 0 | 1 | 0 | 30 | 41407 |

下表进一步区分物理域排除、转换与映射阶段。容量预检可能与约束计数重叠。之前针对 XPU 2.7.1 新增的分布式规则不适用于 ArchLab 2.7.2。
| 运行 | 域排除 | 转换查询 | 转换下界剪枝 | 转换不可行 | 映射基线剪枝 | 恒等映射不可行剪枝 | 容量预检剪枝 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| glm52_residual_norm | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| minimax_dense_ffn | 10 | 110 | 0 | 0 | 0 | 0 | 0 |
| mla_q_kv_a_projection | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| residual_add_rmsnorm | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| BF16_deepseek_compressor_projection_core0 | 0 | 12 | 0 | 0 | 4 | 0 | 0 |
| BF16_deepseek_compressor_projection_full | 24 | 465 | 0 | 0 | 6 | 125 | 0 |
| BF16_glm52_dense_ffn_core0 | 0 | 24 | 0 | 0 | 3 | 0 | 0 |
| BF16_glm52_dense_ffn_full | 40 | 1617 | 0 | 0 | 11 | 103 | 0 |
| strip | 15 | 109 | 0 | 0 | 0 | 0 | 14 |
| whole | 0 | 0 | 0 | 0 | 0 | 0 | 30 |

## 3. 每个 Block 的构成与执行路径

Block 指实际送入后端的执行段。算子按导入顺序列出，分支关系以张量名为准。D 表示全局 DRAM，C 表示 Core0 RSRAM，A(行绑定,列绑定) 表示 4×4 全核 RSRAM。复制表示相应网格轴未绑定。来源与请求不同表示发生了供数变换，段时延已含后端计费。表中记录的是边界位置，段内核利用率无法由此确定。

### glm52_residual_norm 

| 段 | 算子 | 来源 | 请求输入 | 输出 | ns |
| --- | --- | --- | --- | --- | --- |
| 1 | to/cast → to_1/cast → add/map → to_2/cast → to_3/cast → square/map → mean/map → add_1/map → rsqrt/map → to_4/cast → mul/map → to_5/cast → to_6/cast → to_7/cast → mul_1/map → to_8/cast | p_weight=C<br>residual=C<br>x=C | p_weight=C<br>residual=C<br>x=C | to_2=C<br>to_8=C | 1730 |

最终保留 to_2=C，to_8=C。

### minimax_dense_ffn 

| 段 | 算子 | 来源 | 请求输入 | 输出 | ns |
| --- | --- | --- | --- | --- | --- |
| 1 | matmul/contract → getitem/materialize → getitem_1/materialize → clamp/map → clamp_1/map → add/map → mul/map → mul_1/map → sigmoid/map → mul_2/map | p_w_gate_up=C<br>x=C | p_w_gate_up=C<br>x=C | mul_2=C | 1152 |
| 2 | matmul_1/contract | mul_2=C<br>p_w_down=A(复制,matmul_1:feature) | mul_2=A(x:d0,复制)<br>p_w_down=A(复制,matmul_1:feature) | matmul_1=A(x:d0,matmul_1:feature) | 472 |

最终保留 matmul_1=A(x:d0,matmul_1:feature)。

### mla_q_kv_a_projection 

| 段 | 算子 | 来源 | 请求输入 | 输出 | ns |
| --- | --- | --- | --- | --- | --- |
| 1 | matmul/contract → getitem/materialize → getitem_1/materialize → getitem_2/materialize | hidden=C<br>p_weight=C | hidden=C<br>p_weight=C | getitem=C<br>getitem_1=C<br>getitem_2=C | 315 |

最终保留 getitem=C，getitem_1=C，getitem_2=C。

### residual_add_rmsnorm 

| 段 | 算子 | 来源 | 请求输入 | 输出 | ns |
| --- | --- | --- | --- | --- | --- |
| 1 | to/cast → to_1/cast → add/map → square/map → mean/map → add_1/map → rsqrt/map → mul/map → to_2/cast → mul_1/map → to_3/cast → to_4/cast | p_weight=C<br>residual=C<br>x=C | p_weight=C<br>residual=C<br>x=C | to_3=C<br>to_4=C | 1033 |

最终保留 to_3=C，to_4=C。

### deepseek_compressor_projection 

| 段 | 算子 | 来源 | 请求输入 | 输出 | ns |
| --- | --- | --- | --- | --- | --- |
| 1 | matmul/contract | p_kv=A(matmul:feature,matmul:feature)<br>x=A(复制,复制) | p_kv=A(matmul:feature,matmul:feature)<br>x=A(复制,复制) | matmul=A(matmul:feature,matmul:feature) | 257 |
| 2 | to/cast | matmul=A(matmul:feature,matmul:feature) | matmul=C | to=C | 1143 |
| 3 | to_1/cast | to=C | to=C | to_1=C | 554 |
| 4 | matmul_1/contract | p_gate=A(matmul_1:feature,matmul_1:feature)<br>x=A(复制,复制) | p_gate=A(matmul_1:feature,matmul_1:feature)<br>x=A(复制,复制) | matmul_1=A(matmul_1:feature,matmul_1:feature) | 257 |
| 5 | to_2/cast | matmul_1=A(matmul_1:feature,matmul_1:feature) | matmul_1=C | to_2=C | 1143 |
| 6 | to_3/cast | to_2=C | to_2=C | to_3=C | 554 |
| 7 | reshape/materialize | to_1=C | to_1=C | reshape=C | 200 |
| 8 | reshape_1/materialize | to_3=C | to_3=C | reshape_1=C | 200 |

最终保留 reshape=C，reshape_1=C。

### glm52_dense_ffn 

| 段 | 算子 | 来源 | 请求输入 | 输出 | ns |
| --- | --- | --- | --- | --- | --- |
| 1 | matmul/contract | p_gate=A(matmul:feature,matmul:feature)<br>x=A(复制,复制) | p_gate=A(matmul:feature,matmul:feature)<br>x=A(复制,复制) | matmul=A(matmul:feature,matmul:feature) | 175 |
| 2 | to/cast | matmul=A(matmul:feature,matmul:feature) | matmul=C | to=C | 654 |
| 3 | matmul_1/contract | p_up=A(matmul_1:feature,matmul_1:feature)<br>x=A(复制,复制) | p_up=A(matmul_1:feature,matmul_1:feature)<br>x=A(复制,复制) | matmul_1=A(matmul_1:feature,matmul_1:feature) | 175 |
| 4 | to_1/cast | matmul_1=A(matmul_1:feature,matmul_1:feature) | matmul_1=C | to_1=C | 654 |
| 5 | sigmoid/map | to=C | to=C | sigmoid=C | 257 |
| 6 | mul/map | sigmoid=C<br>to=C | sigmoid=C<br>to=C | mul=C | 300 |
| 7 | mul_1/map | mul=C<br>to_1=C | mul=C<br>to_1=C | mul_1=C | 300 |
| 8 | to_2/cast | mul_1=C | mul_1=C | to_2=C | 288 |
| 9 | matmul_2/contract | p_down=A(复制,matmul_2:feature)<br>to_2=C | p_down=A(复制,matmul_2:feature)<br>to_2=A(x:d0,复制) | matmul_2=A(x:d0,matmul_2:feature) | 666 |
| 10 | to_3/cast | matmul_2=A(x:d0,matmul_2:feature) | matmul_2=C | to_3=C | 444 |
| 11 | to_4/cast | to_3=C | to_3=C | to_4=C | 155 |
| 12 | to_5/cast | residual=C | residual=C | to_5=C | 155 |
| 13 | to_6/cast | to_4=C | to_4=C | to_6=C | 155 |
| 14 | add/map | to_5=C<br>to_6=C | to_5=C<br>to_6=C | add=C | 150 |
| 15 | to_7/cast | add=C | add=C | to_7=C | 155 |

最终保留 to_7=C。

### tilelang_projection_norm_projection 

| 段 | 算子 | 来源 | 请求输入 | 输出 | ns |
| --- | --- | --- | --- | --- | --- |
| 1 | matmul/contract → to/cast → to_1/cast → add/map → to_2/cast → to_3/cast → square/map → mean/map → add_1/map → rsqrt/map → to_4/cast → mul/map → to_5/cast → to_6/cast → to_7/cast → mul_1/map → to_8/cast | p_gamma=D<br>p_w0=C<br>residual=D<br>x=D | p_gamma=D<br>p_w0=C<br>residual=D<br>x=D | to_2=C<br>to_8=C | 32505 |
| 2 | matmul_1/contract | p_w1=A(复制,matmul_1:feature)<br>to_8=C | p_w1=A(复制,matmul_1:feature)<br>to_8=A(x:d0,复制) | matmul_1=A(x:d0,matmul_1:feature) | 3915 |

最终保留 matmul_1=A(x:d0,matmul_1:feature)，to_2=C。

## 4. Winner 是否合理

| 样例 | 判断依据与证据强度 |
|---|---|
| MLA Projection | 单段 Core0 保留三个输出，省去独立切片边界。121 次查询仅 4 个可行结果，315 ns 是本轮可行候选中的选择。没有同后端的另一切法对照。 |
| GLM52 Residual Norm | 两个结果留在 Core0，726 次查询有 718 次不可行。归一化和类型转换组合对分布式实现有约束，不能由此断定单核计算更快。 |
| Residual + RMSNorm | 同样只有 8 个可行结果，1033 ns 体现了单段路径可行。与 GLM52 的算子和输出不同，不能直接用两个时延算加速比。 |
| MiniMax Dense FFN | 首段 1152 ns，第二段 472 ns。前段集中处理切片和门控，末段开放分布式投影。Beam 1 丢弃 5 个标签，仍可能错过能降低后段代价的前段放置。 |
| DeepSeek Compressor 变体 | 同精度同切分下 7154 → 4308 ns，降低 39.8%。两次矩阵段各从 2271 降至 257 ns，随后 Cast 各从 552 升至 1143 ns。净节约 2846 ns，重分布相关的后段开销没有抵消计算收益。 |
| GLM52 Dense FFN 变体 | 14908 → 4683 ns，降低 68.6%。三个矩阵段合计从 12262 降至 1016 ns，其他段合计增加 1021 ns。计算节约足以覆盖附加成本。 |
| Projection-Norm-Projection | 前段 32505 ns，后段 3915 ns。to_2 保留在 Core0，末段只接收 to_8 和权重，两个图输出都存在。比整段 41407 ns 低 12.0%，但整段限制在 Core0 与 DRAM，两段允许全核。无法把收益单独归给透传处理或切分。 |

## 5. 可信度、失败项及复现

- 已检查十份成功 JSON 的分段时延和，按实际分段方式重新导入七份 winner 输入核对段数。ArchLab 给出的是代价估计，未做真机计时或硬件逐元素正确性验证。所有 winner 均为有限搜索下的已知可行解。单段案例没有跨段继承决策。
- [首轮](../artifacts/arch_auto7/run.sh) 使用自动切分。DeepSeek 和 GLM52 FFN 在第 3 段遇到复合 Matmul 和 FP32 Dense 支持限制。[夜间批次](../artifacts/arch_night/report.md) 将原始模型改为逐算子后，Core0 与 full 两域仍在第 3 个算子失败。Projection 原始自动切分的末段含透传值，后续用[独立实验脚本](../artifacts/arch_night/tile.py)分离透传或合成整段。未改 XPU 或 ArchLab 源码。
- [变体生成脚本](../artifacts/arch_retry/prepare.py) 将 Matmul 改用 BF16 操作数，再将结果转回 FP32。样例输入的最大绝对误差为 DeepSeek 两输出 0.000244140625、0，GLM52 为 0.015625。变体不替代原始 FP32 的正确性结论。
- [夜间命令](../artifacts/arch_night/night.sh) 对逐算子采用 Beam 4，对 Projection 两种方案采用 Beam 1。Core0 对照域含 DRAM。失败项的查询量未知。复跑前另存输出目录以免覆盖记录。
- 下一轮优先固定 full 域对比 Projection 的整段与两段，再扩大 MiniMax 的 Beam，记录最优值是否稳定。两个 BF16 案例应在更多输入上验证误差容限。
