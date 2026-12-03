# [placed-block] 固定 Physical Placement 下增加 Compute Mapping 搜索并开放多核 Matrix Placement

## 背景

XPU 2.7 placed-block API 已经能接收完整 source inventory、requested input physical
placements 和 requested output physical placements，并返回联合搬运、计算、输出处理后的
makespan、custody 和 next inventory。

当前实现将 requested input physical placement 直接当作 compute placement。对于
Matrix，只要 requested inputs 展开到多个 core，就在
xpu_roofline/application/placed_block.py 中直接返回：

    2D matrix placement is represented, but automatic SUMMA binding is not yet exposed by this API

这会使 placed-block 无法使用 XPU 内部已经存在的 SUMMA、gather_full_k、
gather_k_rounds、native_fanout 和 ring AllGather 实现。

## 期望语义

Placed-block 保持当前 boundary contract：

    source inventory
      -> existing boundary delivery
    requested input physical placements
      -> compute mapping / implementation search
    requested output physical placements

新增的 compute search 不插入额外 layout conversion。每个 candidate 必须：

1. 直接摄入固定的 requested input member regions。
2. 自然产生固定的 requested output member regions。
3. 允许使用 implementation 自身声明的 AllGather、native fanout、SUMMA panel
   communication、ReduceScatter 等内置通信。
4. 使用现有 scheduler 对完整 mapping 计价。

显式 requested outputs 模式返回满足该固定 output state 的最低 makespan 结果。
requested_outputs 为空时，返回所有不同自然 output/inventory states 的最低成本
frontier。每个结果在 metrics 中记录选中的 mapping geometry、implementation recipe 和
collective strategy。

### Placement 的三种角色

本 issue 中三类 placement 含义固定：

1. source placement 是 source_inventory 中已经存在的实际 materialization。
2. requested input placement 是现有 boundary delivery 完成后、compute search 开始前的
   固定 physical placement。
3. compute mapping 是 operation iteration space 到 execution group/member/local work
   的映射，不是新的 tensor physical placement。

source placement 到 requested input placement 继续使用现有 BoundaryTransfers。Compute
search 不改变 requested input placement，也不在 requested input 与 compute mapping 之间
增加新的 tensor layout conversion。

### Physical Placement 到 Mapping Geometry 的翻译

固定 operation semantics、requested input placements 和 requested output placement 后，
mapping geometry 应由约束翻译器推导，而不是对所有 geometry 做无约束穷举。

翻译器求解：

    operation logical axes
    + input member-region ownership
    + requested output member-region ownership
    -> compatible compute mapping geometries

例如 GEMM 的 inputs 为 X[M,K] 和 W[K,N]，requested output 为 Y[M,N]。若 physical
placements 已表达：

    X: row -> M, column -> K
    W: row -> K, column -> N
    Y: row -> M, column -> N

则直接兼容的 geometry 通常唯一：

    execution group = all_cores_2d
    row -> M
    column -> N

复制、extent=1、对称 mesh axis 或 partial-reduction 语义可能使同一 physical
placement 对应少量多个 geometry。因此翻译结果应为 0、1 或少量候选集合。

翻译器只判断 geometry 兼容性，不选择 implementation，也不插入 layout conversion。

### Mapping Geometry 与 Implementation

内部处理分成两层，不能混为一个 candidate：

1. Mapping geometry 决定 execution group、operation axes 到 group axes 的绑定、每个
   member 负责的 local output region，以及 partial-reduction axes。
2. Implementation 决定该 geometry 下使用的 recipe、panel size、K rounds、buffering、
   operand delivery、AllGather/SUMMA/native fanout 和 output publication。

例如 row=M、column=N 是一个 mapping geometry。gather_full_k、gather_k_rounds 和
SUMMA 是这个 geometry 下的不同 implementation candidates。

### 直接兼容的形式化条件

Compute candidate 可以摄入 requested physical inputs，当且仅当：

1. Candidate 对每个 input 声明的 source logical regions 与 requested input states 的
   regions 完全相同。
2. Candidate 使用的 execution members 都能从这些 requested states 获得其声明的输入。
3. Candidate 不要求在 compute search 边界前生成另一种 persistent tensor layout。
4. dtype、completeness、local format、alignment 和 storage contract 满足 implementation。

Mapping implementation 内部声明的 AllGather、broadcast、SUMMA panel exchange、
ReduceScatter 和 local staging 属于 compute implementation，不算额外 layout conversion。

Output candidate 兼容，当且仅当其自然 terminal output states 与显式 requested output
placements 在 logical region、member ownership、memory、dtype 和 completeness 上一致。
Compute search 不在自然 output 与 requested output 之间插入额外 reshard。

### 搜索完备性的范围

首先完整求出 fixed physical placements 对应的全部兼容 mapping geometries。随后对每个
兼容 geometry，穷举 resolved hardware + semantic operation + implementation catalog
中全部适用 implementation recipes。

这里的完备性只针对 XPU 已声明的 catalog，不宣称覆盖任意可能的分布式算法。单个
candidate unsupported/infeasible 只排除该 candidate。

## 当前实现断点

PlacedBlockSession._evaluate 当前流程：

1. external_states 将 requested inputs 展开为 member-local target states。
2. BoundaryTransfers 完成 source inventory 到 requested targets 的 delivery。
3. core0 请求直接把所有 operation assignment 固定到 core0。
4. 多核 pointwise 调用 local_pointwise_operations。
5. 多核 Matrix 在 compute mapping 选择前直接 rejected。

随后 placed-block 使用 bind_actual_member_implementations。该入口明确拒绝
axis_shards、partial_reduction_group_axes、parameter_grid_communication、
parameter_grid_activation_delivery 和 parameter_grid_output_distribution，因此无法进入
parameter-grid/SUMMA pipeline。

XPU 正常 imported-card 路径已经具备所需能力：

- schedule_imported_card_with_mapping
- resolve_generic_card_recipes
- bind_mixed_card_implementations
- prepare_parameter_grid
- infer_ring_all_gather_plan / lower_ring_all_gather
- gather_full_k / gather_k_rounds / SUMMA recipes

## 本地验证

在 A4E、BF16 GEMM 上，手工固定相同 mapping geometry：

    4x4 mesh
    row -> M
    column -> N

分别选择现有 implementation recipes，全部通过正常 imported-card、
parameter-grid、collective lowering 和 greedy scheduler 计价。

### M=128, K=128, N=128

| Strategy | Feasible | Latency ns | Tasks |
|---|---:|---:|---:|
| core0 | yes | 1937.500 | 34 |
| gather_full_k | yes | 3340.625 | 408 |
| SUMMA | yes | 3962.500 | 728 |
| gather_k_rounds | no | - | - |

### M=512, K=128, N=128

| Strategy | Feasible | Latency ns | Tasks |
|---|---:|---:|---:|
| gather_full_k | yes | 7065.625 | 408 |
| core0 | yes | 7221.875 | 130 |
| SUMMA | yes | 7926.563 | 728 |
| gather_k_rounds | no | - | - |

M=512 时 gather_full_k 比 core0 快约 2.16%。因此 placed-block 当前统一拒绝
all-core Matrix 会漏掉真实更优 candidate。

gather_k_rounds 的失败是具体 storage contract 不满足：

    parameter_staging.gather_full_k:
    each complete Tensor operand requires one declared data allocation pool

该失败应只排除这一 implementation candidate。

## 建议实现

在 PlacedBlockSession._evaluate 完成 requested input target materialization 后增加
physical-layout-to-mapping translation，再对翻译结果枚举 implementation。第一版
implementation 集合：

- core0 recipe
- all_cores_cells + gather_full_k
- all_cores_cells + gather_k_rounds
- all_cores_cells + SUMMA

每个候选先检查 requested input/output member regions 是否直接兼容，再复用：

    resolve_generic_card_recipes
    apply_card_mapping_choices
    prepare_imported_card_program
    bind_mixed_card_implementations
    prepare_card_mapping
    schedule_prepared_card

Fixed requested inventory 应通过 source_states 和 SourceInventoryPolicy.FIXED 进入
prepare_card_mapping。Side inventory、capacity verification、terminal custody、cache 和
metrics 继续复用 placed-block 当前 owner。

推荐的搜索伪代码：

    input_states = materialize_requested_inputs(source_inventory, requested_inputs)
    geometries = translate_physical_layouts_to_mappings(
        program, input_states, requested_outputs, context
    )

    evaluations = []
    for geometry in geometries:
        if not input_regions_match(geometry, input_states):
            continue
        for implementation in implementations_for(geometry, context):
            if not implementation_storage_contract_matches(implementation, input_states):
                continue
            natural_outputs = implementation.natural_output_states(program)
            if requested_outputs is not None and not exact_output_match(
                natural_outputs, requested_outputs
            ):
                continue
            evaluations.append(schedule_existing_pipeline(
                geometry, implementation, input_states, natural_outputs
            ))

    return min_cost_frontier_by_state(
        evaluations,
        key=(output_placements, next_inventory_state_signature),
    )

## API 输出建议

PlacedBlockCostResult.metrics 增加 compute_mapping 和 candidate_summary，至少包含：

    mapping_mode
    mapping_candidate_id
    implementation
    parameter_grid_mode
    evaluated candidate count
    feasible candidate count

Cache identity 和 evidence digest 需要包含 mapping/recipe candidate identity。

## 公共接口定义

PlacedBlockSession.evaluate 的参数保持不变：

    evaluate(
        source_inventory,
        requested_inputs,
        requested_outputs=None,
    )

语义定义：

1. source_inventory 描述调用开始时全部 live materializations。
2. requested_inputs 是 boundary delivery 的固定结果，也是 compute-search 的固定输入
   physical placements。
3. requested_outputs 非空时，每个返回结果必须精确满足这些 output placements。
4. requested_outputs 为空时，返回按 output placements 和 next_inventory state signature
   区分的自然状态 frontier。
5. 对同一个可观察 output/inventory state，只保留 makespan 最低的 compute candidate。
6. retained_inputs 和 next_inventory 必须来自对应 frontier winner 的真实 terminal
   custody。
7. latency_ns 是 boundary delivery、mapping 内置 communication、compute 和 terminal
   publication 的联合 makespan。

返回类型保持 tuple。显式 requested outputs 通常返回一个最低成本结果；自然 output
模式可返回多个不同状态。

### 错误语义

- InvalidPlacementRequest 表示请求结构或 inventory 身份错误，应终止整个请求。
- UnsupportedPlacementContract 表示一个 compute candidate 不受支持，应继续评估其他
  candidates。
- InfeasiblePlacementTransition 表示一个 candidate 违反容量、路由或硬件约束，应继续
  评估其他 candidates。
- InternalXpuError 或未预期异常必须保留 candidate identity 和完整请求证据。存在其他
  成功 candidate 时可以返回成功结果并在 metrics 中报告错误 candidate；全部 candidate
  都发生内部错误时，整个 evaluate 应失败。

### Candidate 与 Cache Identity

每个 candidate identity 至少包含：

    mapping_mode
    execution_group
    group_axis_bindings
    partial_reduction_group_axes
    mapping_candidate_id
    implementation recipe id
    parameter_grid_mode
    panel/buffer/reuse parameters

Preparation cache、schedule cache、evidence digest 和 metrics 必须包含该 identity，避免
不同 compute candidates 错误共享缓存。

## 验收标准

1. Placed-block 对兼容的 all-core BF16 Matrix placement 不再统一返回 SUMMA unsupported。
2. 固定 physical placements 下能比较 core0、gather_full_k、gather_k_rounds 和 SUMMA。
3. Compute search 不插入 requested placement 之外的额外 layout conversion。
4. Mapping implementation 内置的 collective 被正常计费并进入 schedule。
5. 单个 candidate unsupported/infeasible 不影响其他 candidates。
6. 返回 winner 的 mapping、implementation、collective evidence 和完整 custody。
7. 现有 core0 Matrix、多核 pointwise、inventory handoff 和 capacity tests 保持通过。
8. 至少提供一个 shape，使 all-core candidate 的 makespan 低于 core0。A4E
   M512/K128/N128 gather_full_k 是已验证例子。
9. requested_outputs 为空时，至少覆盖两个不同自然 output placement 的 frontier 测试，
   并验证同一 output/inventory state 只保留最低 makespan candidate。

## 非目标

- 不要求首版自动生成新的 SUMMA 算法。
- 不要求 optimizer 参与 compute mapping 选择。
- 不在 compute search 中增加额外 physical layout conversion。
- 不改变现有 source inventory、requested placement 和 custody 公共 contract。
