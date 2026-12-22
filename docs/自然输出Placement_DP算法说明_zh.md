# 自然输出 Placement DP：算法与剪枝说明

## 目标

对 PT2 切分得到的有向 kernel/stage 图，选择每个**持久存活 tensor**的 physical
placement，使总的 XPU simulated latency 最小。XPU 负责一个 stage 内的供数、计算映射、
通信和调度；optimizer 只搜索跨 stage 的输入库存状态。

本算法有一个重要边界：**输入 placement 是搜索变量，输出 placement 不是搜索变量。**
对固定输入库存，XPU placed-block API 自然返回一组相互兼容的完整输出 inventory frontier；
DP 将每个实际返回的输出 placement/custody 当作下一层状态。

因此不得为每个输出 tensor 枚举 placement 再调用 XPU。那会把后端实现选择误当成
optimizer 的用户决策，并在多输出 block 中造成指数级重复调度。

## 状态、动作与接口

设第 `i` 个 stage 为 `K_i`，其输入为 `I_i`、输出为 `O_i`。

```text
label = (
    g,                         # 到当前边界的累计 ns
    inventory,                 # live tensor -> physical placement
    artifacts,                 # XPU opaque custody / producer artifact
    initial_placements,        # 仅 preplaced 模式记录
    path
)
```

对于一个 label，optimizer 只枚举 `I_i` 的候选 placement 组 `Q`：

```text
XPU.evaluate(
    source_inventory = inventory + artifacts,
    requested_inputs = Q,
    requested_outputs = None,  # 必须省略：请求自然输出 frontier
)
  -> [(latency, actual_outputs, retained_inputs, next_artifacts), ...]
```

XPU 的每个返回项描述一组完整且兼容的末端库存；不能把不同返回项中每个输出
tensor 的最低 latency 拼成一个并不存在的状态。

## 主算法伪代码

```text
function OPTIMIZE(problem, domains, xpu, initial_policy):
    labels = INITIAL_LABELS(problem, domains, initial_policy)

    for K in stable_topological_order(problem.kernels):
        next_labels = empty map  # (placement state, custody signature) -> best label
        baseline_cost = empty map
        identity_feasible = empty map

        # identity-first 保证先知道各输入 placement 的无转换 mapping 能否成立。
        requests = IDENTITY_FIRST(labels, K.inputs, domains)

        for (label, Q, is_identity) in requests:
            S = label.inventory restricted to K.inputs

            if is_identity:
                identity_feasible[Q] = UNKNOWN
            else:
                if identity_feasible[Q] == FALSE:
                    continue  # 无转换 mapping 都不可行，转换不会使其可行

                transition = xpu.estimate_transition(S, Q, label.artifacts)
                if transition.status == INFEASIBLE:
                    continue
                if HAS_UPPER_BOUND(label.g, transition.lower_bound):
                    continue
                if SAFE_MAPPING_BOUND_PRUNES(S, Q, transition, baseline_cost):
                    continue

            frontier = xpu.evaluate(
                source_inventory = label.inventory + label.artifacts,
                requested_inputs = Q,
                requested_outputs = None,
            )

            for candidate in frontier:
                if candidate.actual_outputs are outside domains:
                    continue
                if candidate violates explicit required-output constraint:
                    continue

                if is_identity:
                    identity_feasible[Q] |= candidate.feasible
                    baseline_cost[Q] = min(baseline_cost[Q], candidate.latency)

                if not candidate.feasible:
                    continue

                state = UPDATE_LIVE_STATE(
                    label.inventory,
                    candidate.retained_inputs,
                    candidate.actual_outputs,
                    K,
                )
                custody = UPDATE_ARTIFACTS(label.artifacts, candidate, state)
                if not CAPACITY_AND_CUSTODY_VALID(state, custody):
                    continue

                MERGE_BY_MIN_COST(
                    next_labels,
                    key=(state, xpu.state_signature(state, custody)),
                    label=EXTEND(label, candidate, state, custody),
                )

        if next_labels is empty:
            fail("no feasible physical transition")
        labels = optional_beam_limit(next_labels)

    return minimum_cost(labels satisfying explicit final constraints)
```

`MERGE_BY_MIN_COST` 只能合并 physical placement 与 custody/artifact signature 都相同的
label。相同 tensor placement 不代表 producer pipeline、版本、region 或对齐相同。

## 初始与最终边界

```text
dram:
    初始库存使用 problem 指定的 inventory；首次使用可能有转换。

preplaced:
    graph input 在其首次进入切分 block 时枚举 placement，准备成本为零；
    尚未进入的输入不占 live-state capacity，也不扩大前面层的状态空间；
    每一组首次使用时都是 identity 请求。

gather:
    明确要求最终 graph outputs 位于 DRAM。

retain:
    不强制最终 placement；保留 XPU 自然返回的最终 inventory。
```

在 `preplaced` 的第一层，所有请求均为 identity。因此，identity mapping
infeasibility 剪枝无法在**首次** evaluate 前触发：必须至少问一次 XPU 才能知道
“该输入 placement 下无转换 mapping 不成立”。这个结论可用于同层后续非 identity 请求，
以及后续 stage 的转换请求。

## 安全剪枝

### 1. transition infeasible

如果 `estimate_transition(S, Q)` 明确返回 `infeasible`，跳过完整 evaluate。`unknown`
必须继续 evaluate，不能当作 infeasible。

### 2. identity mapping infeasible

若 `Q -> Q` 的自然输出 frontier 无可行项，则所有 `S != Q` 的请求均跳过。理由是
转换仅改变进入 kernel 的交付；它不能使相同 requested-input placement `Q` 的 kernel
mapping 突然存在。

### 3. mapping baseline bound

若后端满足“相同 requested inputs 的 mapping/output/custody 与 source inventory 无关”的
分解合同，可用 identity mapping 成本 `B(Q)` 与 transition 下界 `L(S,Q)` 比较当前
complete upper bound 或 identity baseline。仅使用严格安全的不等式；相等候选必须保留。

### 4. 容量和 custody

在调用 XPU 前可做保守的输入/工作区容量下界过滤；XPU 返回后必须再次检查完整 live
inventory 与 artifact custody。自然输出不能因为不在选定 domain 内而抛异常，应作为该
frontier item 被过滤。

## 复杂度与本实现的修复

令一个 stage 有 `r` 个输入、每个输入至多 `P` 个 placement，XPU 对固定输入返回
`F` 个自然输出 frontier item。

```text
正确：每个 DP label 最多 O(P^r) 次 XPU evaluate，处理 O(F) 个返回项。
错误：若再枚举 s 个输出，则会变为 O(P^(r+s)) 次 XPU evaluate。
```

MLA 自动合段有两个输入、三个输出。过去的错误实现以约 10 个可编码 placement
枚举输入和输出，形成约 `10^2 * 10^3 = 100,000` 个固定输出请求；改为自然输出后，
同一 `distributed + preplaced + retain` probe 只有 144 个输入请求，测得约 1.52 秒。
这项变化只消除了不属于问题定义的输出搜索；它不保证 XPU 对某个 all-core mapping
本身可行。

## 正确性不变量

1. 所有返回 output placement 必须属于当前 optimizer domain。
2. 输出 frontier item 以 XPU 返回的完整 inventory 为单位保留。
3. `mesh_as_line` 不得被静默编码为 `full_shard(axis, axis)`。
4. `unknown` transition 不能剪枝。
5. beam 是近似模式；只有不设 label budget 的 DP 才声称 exact，且 exact 仅相对于
   XPU 可表达且返回的 frontier。
6. XPU simulated ns、TileLang/gem5 cycles 与真实硬件时间是不同计时口径，不能直接
   求 speedup。
