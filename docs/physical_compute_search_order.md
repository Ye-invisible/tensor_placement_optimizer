# 物理放置、计算放置与供数方案的搜索顺序

## 1. 问题中的三个层次

### 1.1 物理放置 Physical Placement

物理放置描述 tensor 在 kernel 之外长期如何存在，是 DP 状态的一部分：

```text
PhysicalPlacement
  分片或复制方式
  所在 memory 与成员归属
  本地存储格式
  是否为 partial value
```

例如：

```text
完整 tensor 位于全局 DRAM
完整 tensor 位于 core0 RSRAM
M 维分片位于各 core RSRAM
K 维分片产生的 partial sum 位于 RSRAM
packed weight shards 位于 WSRAM
```

这是较大的搜索空间。

### 1.2 计算放置 Compute Placement

计算放置只在一个 kernel 执行期间存在：

```text
ComputePlacement
  计算轴到物理计算轴的绑定
  tile 由哪个 core/member 负责
  使用哪个 function unit/execution group
  reduction 由谁完成
```

例如：

```text
Dense 的 M tile 沿物理 row 分配
Dense 的 N tile 沿物理 col 分配
SUMMA 中 C[i,j] 由 core(row=i,col=j) 负责
```

计算放置的候选通常比物理放置少，kernel 完成后不进入 DP 状态。

### 1.3 供数方案 Delivery Plan

供数方案连接物理放置和计算放置：

```text
持久物理数据
  -> 供数/通信
  -> kernel 内临时 tile 或 panel
  -> 计算
```

基本模式：

```text
direct
  物理数据已经位于计算 owner 可直接读取的位置

pre-materialized
  kernel 开始前生成完整目标 materialization

streamed
  kernel 执行期间逐 tile/panel 传输，并与计算流水重叠
```

SUMMA 属于典型 streamed 模式。A/B 不需要先转换成某个完整的新物理
placement，而是每轮传输一个 panel。

## 2. 两 Kernel、四 Tensor 例子

计算 Block：

```text
K0: H[M,N] = X[M,K] @ W[K,N]
K1: Y[M,N] = SiLU(H[M,N])
```

四个 tensor：

```text
X[M,K]  activation
W[K,N]  parameter
H[M,N]  intermediate
Y[M,N]  block output
```

假设物理 mesh 为：

```text
row x col = 4 x 4
```

Block 初始/最终边界固定为：

```text
X 初始位于 DRAM
W 初始位于 DRAM
Y 最终必须位于 DRAM
```

DP 的主要中间状态变量是 `H` 的物理放置。

## 3. 四个 Tensor 的候选物理放置

为便于说明，第一版只考虑 `row_major`、`partial=None`，以及少量
DRAM/RSRAM 候选。

### 3.1 X[M,K]

```text
X_D     完整 X，位于 DRAM
X_R     完整 X，位于某个/每个需要的 RSRAM owner
X_M     M 维分片，shards 位于 RSRAM
X_K     K 维分片，shards 位于 RSRAM
X_MK    M、K 二维分片，shards 位于 RSRAM
```

### 3.2 W[K,N]

```text
W_D     完整 W，位于 DRAM
W_R     完整 W，位于本地 SRAM/WSRAM
W_K     K 维分片
W_N     N 维分片
W_KN    K、N 二维分片
```

### 3.3 H[M,N]

```text
H_D       完整 H，位于 DRAM
H_R       完整 H，位于 RSRAM
H_M       M 维分片
H_N       N 维分片
H_MN      M、N 二维分片
H_M_PK    M 维分片，且仍为 K 归约产生的 partial sum
H_N_PK    N 维分片，且仍为 K 归约产生的 partial sum
```

`H_M_PK/H_N_PK` 不能直接被 SiLU 消费，必须先完成归约。

### 3.4 Y[M,N]

Block ABI 要求最终 DRAM，因此 DP 的最终允许状态只有：

```text
Y_D
```

K1 可以先产生 RSRAM/sharded Y，但同一个 action 必须包含最终写回或
collective，使实际输出满足 `Y_D`。

## 4. K0 Dense 的计算放置候选

Dense 的语义轴：

```text
M：输出行轴
N：输出列轴
K：归约轴
```

示例计算放置：

### C0：单核计算

```text
compute owner: core0
M/N/K 均不跨 core 分配
```

可从 `X_D/W_D` staging 到本地 memory，原生输出通常为 `H_R`。

### C1：M 沿 row 分配

```text
M -> row
```

每个 row group 负责一部分 M。原生输出可为 `H_M`。

### C2：N 沿 col 分配

```text
N -> col
```

每个 col group 负责一部分 N。原生输出可为 `H_N`。

### C3：SUMMA M/N 二维计算

```text
M -> row
N -> col
```

每个 core `(row,col)` 负责一个 `H[M_tile,N_tile]`，原生输出为
`H_MN`。X/W 的物理放置可以与计算放置不同，由 panel delivery 连接。

### C4：K 沿 col 做并行归约

```text
M -> row
K -> col
```

每个 col 只计算一部分 K，原生输出为：

```text
H_M_PK = H_M + partial_state=sum:col
```

需要 AllReduce/ReduceScatter 后才能得到 complete H。

## 5. K0 的供数方案候选

供数候选取决于 `X/W` 的当前物理放置和选中的计算放置。

### 示例 A：SUMMA + 已匹配的物理分片

```text
X physical = X_MK
W physical = W_KN
compute = C3 SUMMA
```

每轮 K：

```text
X panel 沿对应方向广播
W panel 沿对应方向广播
通信与 Tensor compute 流水重叠
```

候选 action：

```text
X_MK + W_KN
  -> streamed panel broadcasts
  -> SUMMA compute
  -> H_MN
```

### 示例 B：SUMMA + DRAM 输入

```text
X physical = X_D
W physical = W_D
compute = C3
```

候选 delivery 可能为：

```text
逐 panel 从 DRAM 读取并广播
或先 staging 到本地 memory 再广播
```

不同 delivery plan 产生不同 composite candidate。

### 示例 C：K 分片并行归约

```text
X physical = X_K
W physical = W_K
compute = C4
```

计算直接使用本地 K shard，先产生 `H_M_PK`。输出 materialization 可选：

```text
保留 H_M_PK，交给能消费 partial 的后续 kernel
AllReduce 得到 H_M
ReduceScatter 得到另一种 complete shard
```

本例的 K1=SiLU 不能消费 partial，因此若连接 K1，K0 action 或 K1 前的
retained transition 必须完成归约。

## 6. K1 SiLU 的计算放置候选

SiLU 没有 reduction，通常保持输入的空间分片。

```text
P0  单核：H_R -> Y_R
P1  M 分片：H_M -> Y_M
P2  N 分片：H_N -> Y_N
P3  M/N 二维：H_MN -> Y_MN
```

共同约束：

```text
H.partial_state 必须为 None
```

如果当前 `H=H_M_PK`，需要先 AllReduce，再执行 SiLU；这个 AllReduce
可以：

```text
作为 retained transition 单独生成 complete H
或作为 just-in-time delivery 与 SiLU 一起交给 cost model
```

## 7. 未过滤的最大组合空间

若直接做笛卡尔积：

```text
K0:
  5 个 X physical
  x 5 个 W physical
  x 5 个 compute placement
  x 若干 delivery plans
  x 7 个 H output physical

K1:
  7 个 H physical
  x 4 个 compute placement
  x 若干 delivery plans
  x 1 个最终 Y_D
```

仅忽略 delivery 数量，K0 就有：

```text
5 x 5 x 5 x 7 = 875
```

这不是实际应全部 lower/schedule 的数量。

## 8. 如何懒生成实际候选

正确顺序不是先展开 875 个组合，而是：

### 第一步：DP 给出当前物理状态

初始：

```text
X_D
W_D
```

### 第二步：枚举较小的 compute placement

```text
C0, C1, C2, C3, C4
```

### 第三步：按当前物理输入生成可达 delivery

例如当前 `X_D/W_D`：

```text
C0 -> local staging
C1 -> row-oriented staging/distribution
C2 -> col-oriented staging/distribution
C3 -> streamed/staged SUMMA panels
C4 -> K-shard delivery；若无合法路径则拒绝
```

### 第四步：由 compute/result 生成少量原生输出

```text
C0 -> H_R
C1 -> H_M
C2 -> H_N
C3 -> H_MN
C4 -> H_M_PK
```

再根据 Block 后续需求加入有证据的 output materialization：

```text
H_* -> H_D
partial -> complete
```

### 第五步：联合 cost query

一个 K0 candidate 是：

```text
当前 X/W physical placements
+ compute placement
+ kernel-local delivery sub-ops
+ Dense compute sub-ops
+ H output materialization sub-ops
```

整体交给 cost model，返回一个 makespan。

### 第六步：更新 DP 状态

K0 后只保留被正式 materialize 的 H placement。SUMMA panel 等临时数据不进入
DP state。

K1 对每个 H state 重复相同流程，最终只接受 Y_D。

## 9. DP 状态与递推

初始状态：

```text
S0 = {X: X_D, W: W_D}
```

执行 K0 后：

```text
S1a = {H: H_R}
S1b = {H: H_M}
S1c = {H: H_N}
S1d = {H: H_MN}
S1e = {H: H_M_PK}
```

每条状态的累计成本来自相应 K0 composite action。

执行 K1：

```text
H_R  -> P0 -> Y_D
H_M  -> P1 -> Y_D
H_N  -> P2 -> Y_D
H_MN -> P3 -> Y_D
H_M_PK -> AllReduce + P1 -> Y_D
```

递推：

```text
DP[K1,Y_D] = min over H placement and K1 action:
    DP[K0,H] + CostModel(K1 composite action)
```

第一版假设 K0、K1 串行；单个 action 内通信和计算允许 overlap。

## 10. 搜索完整性的层次

不能只说“placement 完整”。需要分别报告：

```text
Physical Placement Catalog Coverage
Compute Placement Coverage
Delivery Plan Coverage
Output Materialization Coverage
Schedule Optimality
```

即使前四项在声明范围内完整，当前 greedy scheduler 仍是：

```text
schedule-approximate
```

## 11. 实施顺序

使用本例按以下顺序实现：

1. 只支持 `X_D/W_D` 初始物理状态；
2. 枚举 K0 的 C0/C1/C2/C3/C4；
3. 先接已有 direct/staging delivery；
4. 实现 C3 的 streamed SUMMA panel delivery；
5. 推导并发布 H_R/H_M/H_N/H_MN/H_M_PK；
6. 为 K1 实现 P0/P1/P2/P3；
7. 实现 partial 到 complete 的归约路径；
8. 强制最终输出 Y_D；
9. 与 whole-program cost model 基线比较；
10. 再扩展多 materialization 和 DAG。

## 12. 当前实验分支需要重构的地方

当前 `KernelMappingContract.required_inputs` 把 compute mapping 绑定到一个必须
提前存在的物理 placement，这无法正确表达 SUMMA streamed panel delivery。

应该改成：

```text
KernelExecutionContract
  compute placement
  operand access/delivery requirements
  native compute result distribution
```

DP 提供当前物理 placement；cost model 根据 contract 构造 direct、staging、
broadcast、streamed 等 delivery，并与 kernel sub-ops 联合调度。

只有被正式保留的 conversion 结果才成为新的 Physical Placement 并进入 DP 状态。

## 13. Per-Tensor Placement Domain 第一版实现

当前实验分支新增了完全独立于 kernel 和 XPU 的枚举器：

```text
enumerate_tensor_placements(TensorSpec, HardwarePlacementDomain)
```

第一版声明范围：

```text
physical axes: row(4), col(4)
storage domains:
  global DRAM
  core0 RSRAM
  all-core RSRAM(row,col)
local format:
  row_major
value state:
  complete
```

对于任意 rank-2 tensor，placement 的局部 slot 使用 TileLang 相同的向上取整
规则；尾部 core 的有效 extent 可以更小。all-core RSRAM 包含 TileLang 的五类
mesh placement：replicated、row shard、col shard、四种 full shard 以及两种
`mesh_as_line`。因此：

```text
global DRAM placements: 1
core0 RSRAM placements: 1
all-core RSRAM TileLang placements: 11
total: 13
```

四个 tensor `X/W/H/Y` 分别得到四个独立 domain：

```text
|Domain(X)| = 13
|Domain(W)| = 13
|Domain(H)| = 13
|Domain(Y)| = 13
```

理论联合空间是 `13^4 = 28561`，但枚举器不构造该笛卡尔积。DP 或后续
action generator只在需要时读取某个 tensor 的 domain。

枚举器已经实现：

- 多个物理轴绑定同一 tensor 轴；
- 未绑定物理轴推导为 replication；
- TileLang `mesh_as_line(dim)`，且不与 `full_shard(dim, dim)` 合并；
- local shard shape 和 bytes 推导；
- 非整除 shape 的 ceiling-rounded local slot 和容量过滤；
- 单 placement 容量过滤；
- canonical placement 去重。

尚未加入：

```text
partial value states
column_major/ZZ/packed 等额外 format
rank-level storage domains
多份同时存在的 materialization inventory
```
