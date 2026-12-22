# 跨 Kernel 张量放置优化：问题定义与当前方案

## 问题定义

给定一个由有向无环计算图表示的深度学习程序，程序被划分为按拓扑序执行的 kernel/segment。每个边界张量不仅具有 shape、dtype 和生产消费关系，还可采用不同的**物理放置**：例如驻留于 DRAM 或片上 SRAM、复制或沿某一张量轴分片、采用特定本地格式，或携带尚未完成归约的 partial 状态。不同放置会改变当前 kernel 的供数、通信和计算代价，也会决定后续 kernel 能否直接复用该张量。因此，本问题不是逐 kernel 选择最快实现，而是联合决定每个存活张量在跨 kernel 边界上的放置，使端到端执行时延最小，同时满足硬件容量、数据依赖、可达转换、输入/输出 ABI 和设备执行可行性等约束。

形式化地，令第 \(i\) 个边界的状态 \(s_i\) 包含所有仍存活张量的物理放置及影响未来执行的后端 custody 信息；动作 \(a_i\) 包含输入供数/转换、kernel 内计算映射以及输出放置。后端给出固定边界条件下的可行性与代价 \(C_i(s_i,a_i)\)，目标为

\[
\min_{a_0,\ldots,a_{n-1}}\sum_{i=0}^{n-1} C_i(s_i,a_i),
\quad s_{i+1}=T_i(s_i,a_i),
\]

其中初始状态由运行时已有张量库存给定，最终状态必须满足图输出的目标放置。该建模允许选择“当前 kernel 略慢、但保留更有利中间张量，从而使全局更快”的路径。

## 可能痛点

1. **组合爆炸。** memory、分片轴、本地格式、partial 状态与多个 live tensor 形成笛卡尔积；多输入、多输出和分支复用进一步扩大状态数。
2. **局部最优不等于全局最优。** 逐 kernel 最快方案可能反复写回 DRAM 或重复执行 AllGather/Reshard，丢失跨 kernel 驻留与转换复用收益。
3. **代价不可简单相加估算。** 真实代价依赖数据当前位置、producer custody、通信与计算重叠、资源竞争及调度结果，需要在固定边界条件下调用设备后端评估。
4. **状态等价性与正确性。** 若合并了未来可观察信息不同的状态，会错误剪枝；若保留全部后端内部细节，又会使状态无法收敛。需要定义最小但充分的 placement/custody 签名。
5. **图切分与放置相互影响。** 切分过细会破坏 fusion、共享 staging 和流水重叠，切分过粗则隐藏可优化的中间边界。
6. **工程可表达性受限。** 设计空间可能包含二维分片、partial reduction 和 retained conversion，但实际后端未必能可靠编码、验证和计价；不可支持的候选必须判为 infeasible，而不能按零成本处理。

## 输入与输出

**输入**包括：（1）保存的 `torch.export` PT2 程序，提供计算图、张量 shape/dtype、参数与状态、别名及生产消费关系；（2）硬件描述，包括拓扑、memory 层次、容量和可用执行资源；（3）运行时边界信息，包括初始张量库存与要求的输出放置；（4）搜索策略，如 exact、beam width、强制/禁止切分。普通用户只需提供 PT2 与硬件，其他信息尽量由前端、运行时和后端推导。

**输出**为端到端最低时延（或近似最低时延）的执行路径：每个 kernel 的源输入放置、实际选用/保留的输入放置、输出放置、单段时延、必要的后端 evidence，以及最终张量放置和搜索统计。输出既可作为编译决策，也可用于解释性能收益与验证可复现性。

## 当前方案

当前系统采用“**外层物理放置 DP + 内层 XPU 固定边界代价查询**”的两层架构。前端从 PT2 导入语义并切分 kernel；外层 DP 逐层枚举当前 live tensor 的候选物理状态，调用 XPU 对给定输入库存和候选输出放置完成 delivery、mapping 与 scheduling，获得可行输出 frontier 及真实估算时延。转移后删除已到 last-use 的张量，检查容量和最终输出约束，并对 placement 与未来相关 custody 签名相同的状态只保留累计时延最低者。无限制 label 数时，DP 在**已声明的状态与转移集合**内满足最优子结构并可得到全局最优解；beam 模式用 Top-K 状态控制规模，但不再保证全局最优。系统还使用可行 baseline 提供上界，以非负累计时延进行安全剪枝。

实现上，优化器与设备后端解耦：优化器只负责 liveness、状态转移、合并与全局选择，XPU 负责设备可行性、kernel 内供数/通信/计算映射和调度计价。物理 domain 对齐 TileLang 的 `replicated`、`row_shard`、`col_shard`、`full_shard` 与 `mesh_as_line` 语义，并额外记录 DRAM、core0 RSRAM、all-core RSRAM 的 residency。当前 XPU physical adapter 仍只对公共 placed-block contract 可表达且能成功映射的子集闭环；尤其该 contract 没有 `mesh_as_line` 的区分字段，adapter 会将该候选判为不可行，绝不伪装成 `full_shard(a, a)`。partial value、ASRAM/WSRAM 和跨 kernel retained conversion 尚未完整支持。因此，当前准确表述应是：外层 DP 对给定候选集合可精确，而单段 XPU 结果是固定边界下的 **best-known cost**，其候选目录可穷举，但底层调度仍可能是近似的。
