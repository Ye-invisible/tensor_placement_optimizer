# Optimizer 搜索空间与 XPU 2.7 构建审计

## 结论

Projection/Norm/Projection 没有跑通，不代表真实 case 不可执行。原版 TileLang 已在
gem5 完成三个 launch，合计 51038 cycles。当前失败来自 optimizer 搜索状态、PT2
切分粒度和 XPU placed-block 实现边界的组合。

## Optimizer 搜索空间

当前 reference domain 固定为 4x4 mesh，包含 DRAM、core0 RSRAM 和 all-core RSRAM。
rank-2 tensor 在 full 模式通常有 11 个 placement。

- global DRAM 一个
- core0 RSRAM 一个
- all-core RSRAM 九个轴绑定

core0 实验只保留前两个，因此每个 tensor 有两个 placement。DP 对每个 kernel 的真实
输入 placement 做笛卡尔积，再枚举输出 placement。修正 passthrough root 后，最终
projection 是两个真实输入和一个输出，core0 模式有 2 x 2 x 2 = 8 个边界组合。
full 模式在过滤 all-core matrix output 后仍有 11 x 11 x 2 = 242 个组合。

PT2 将三个 TileLang launch 分解成 18 个 ATen stage。RMSNorm 内部的 cast、add、
square、mean、rsqrt 和 multiply 都成为 placement 边界。这不是原始程序的合理调优
粒度，也增加了中间库存、转换和 XPU session 数量。

DP 以 tensor_id 到 primary placement 组织候选，同时把 XPU 完整 next_inventory 作为
后端状态保存。原 DRAM copy 和 retained:name RSRAM copy 会同时进入状态签名、容量
检查和下一次 source binding。下一次请求优先绑定与 requested placement 相同的
materialization，其余副本作为 side inventory 原样传给 XPU。

## 已修正的 adapter 限制

旧 adapter 曾人工实施以下限制。

- matrix input placement 变化全部拒绝
- matrix output 只允许 DRAM
- pointwise output 只允许 RSRAM

XPU 公共 API 探针证明这些限制过窄。32x32 单核 matrix 的四种 DRAM/core0 输入输出
组合全部成功。128x512 单核 matrix 在没有 side inventory 时四种组合也全部成功。
现在只过滤 XPU 文档明确不支持的 all-core matrix/SUMMA，其他组合交给 XPU 判定。

透传 graph output 也曾被当成普通可转换 kernel input。最终 projection 的 new_residual
并不参与矩阵计算。修正后它保持 live inventory，但不进入输入 placement 笛卡尔积，
最终 projection 的 core0 组合数从 16 降为 8，full 组合数从 2662 降为 242。

## XPU 2.7 placed-block 构建

每个请求包含完整 source_inventory、所有 block input 的 requested placement，以及所有
block output 的 requested placement。XPU 完成以下步骤。

1. 将 public placement 展开为每个 core 的 BoundaryTensorState。
2. 为 requested input 生成 slice、join 和 reshape 搬运。
3. 选择 ordinary core0 实现，或对 pointwise 生成多核局部实现。
4. 将仍存活但本 block 不读取的 side inventory 加入同一容量问题。
5. 执行 mapping、lowering 和 scheduling，返回 retained inputs、outputs 和完整
   next_inventory。

XPU 当前明确不支持两项能力。

- all-core matrix 的自动 SUMMA binding
- 在线生成新的 DRAM requested-input materialization

此外存在一个实现问题。128x512 matrix 单独运行时 DRAM/core0 四种组合均成功。加入
仍存活的 residual、gamma 和下一层权重后，core0 output 候选会触发
terminal materializations do not reach final program。Provider 将这种候选单独隔离，
不会再遮蔽同一请求中的可行 DRAM output，并统计 backend_candidate_errors。

## 当前 case 的实际失败点

core0 搜索仍在第 10 个 ATen stage 停止。new_residual 在第 4 段形成 core0 RSRAM copy，
第 10 段完成最后一次真实消费。它同时是 graph output，最终 ABI 要求 DRAM。当前 DP
没有“同一逻辑值在最后使用后重新发布到另一 placement”的显式动作。这个值是该 stage
新产生的 output，因此没有可复用的原 DRAM copy。XPU 在完整 side inventory 下生成
该 pointwise DRAM output 时触发 terminal-custody 内部错误，只能形成 RSRAM output。
因此该状态在最终输出约束检查中被删除。

即使绕过这个点，18-stage 路径的最终 projection 仍会遇到 1 MiB core0 容量压力。
launch-aware 三段切分可以缩短临时值生命周期，并允许 Residual/RMSNorm stage 直接把
new_residual 发布到 DRAM、normalized 发布到计算所需 placement。

## 后续实现顺序

1. 按原始三个 TileLang launch 构建 launch-aware segment。
2. 增加显式 publish/conversion 动作，支持 graph output ABI。
3. 从 XPU hardware/capability 构造 domain，替换硬编码 reference domain。
4. 使用 operator-aware transition generator，避免先构造大量 XPU 明确不支持的组合。
5. 保留容量下界剪枝，XPU scheduler 对幸存候选做精确校验。
