# 真实 Block 的 Placement 正确性实验设计

本文只做静态实验设计，不运行 TileLang、XPU 或 PT2。候选来自
`/home/yesimeng/projects/tilelang-samples/samples`，并排除
`placement_optimizer_blocks`。

## 统一符号

- `D`：global DRAM，完整 tensor。
- `C`：core0 RSRAM，完整 tensor。
- `FS(a)`：row、col 都绑定 tensor 轴 `a`，即 16 路 full shard。
- `RS(a)`：只将 row 绑定 tensor 轴 `a`，col 上复制。
- `CS(a)`：只将 col 绑定 tensor 轴 `a`，row 上复制。
- `2D(a,b)`：row 绑定 `a`、col 绑定 `b`。
- 实线：原始计算依赖。
- 虚线：由 placement 不一致诱导的 trans，不属于原始计算图。

每个实验都保留两条执行路径：

1. `fixed baseline`：人工指定每个 kernel 的 input/output placement；
2. `DP search`：只给初始 placement 和最终约束，由 DP 搜索。

两条路径必须调用同一个 XPU cost model，并传递同一种
`XpuBoundaryArtifact`。

## 实验 0：已有最小基准

这是当前已经建立的控制组，不来自 samples：

```mermaid
flowchart LR
    X["X @ D"] --> MM["K0 MatMul"]
    W["W @ D"] --> MM
    MM --> H["H @ FS(M)"]
    H --> SILU["K1 SiLU"]
    SILU --> Y["Y @ D"]
```

人工路径为：

```text
K0: (X@D, W@D) -> H@FS(M)       256 ns
K1: H@FS(M)       -> Y@D           3 ns
total                               259 ns
```

它验证固定计划 runner、producer custody 和线性两 kernel handoff。

## 实验 1：MiniMax Dense FFN

来源：
`samples/minimax_m3/dense_ffn/dense_ffn_tilelang.py`。

原 sample 在一个 TileLang kernel 中实现两次 GEMM 和中间的 clipped
SwiGLU。实验中按数学边界抽取为三个 kernel：

```python
projection = x @ gate_up_weight
gate, up = unpack(projection)
mid = (clamp(up) + 1) * clamp(gate) * sigmoid(1.702 * clamp(gate))
y = mid @ down_weight
```

```mermaid
flowchart LR
    X["X[S,H]"] --> GU["K0 Gate/Up GEMM"]
    WGU["WGateUp[H,2I]"] --> GU
    GU --> P["Projection[S,2I]"]
    P --> ACT["K1 Clipped SwiGLU"]
    ACT --> M["Mid[S,I]"]
    M --> DOWN["K2 Down GEMM"]
    WD["WDown[I,H]"] --> DOWN
    DOWN --> Y["Y[S,H]"]
```

建议先转成等价 PT2 module：

```python
class DenseFfnBlock(torch.nn.Module):
    def forward(self, x, w_gate_up, w_down):
        projection = x @ w_gate_up
        gate, up = projection.chunk(2, dim=-1)
        gate = gate.clamp(max=7)
        up = up.clamp(min=-7, max=7)
        mid = (up + 1) * gate * torch.sigmoid(1.702 * gate)
        return mid @ w_down
```

第一条人工 baseline：

```text
初态：X@D, WGateUp@D, WDown@D
K0：  (X@D, WGateUp@D) -> Projection@FS(S)
K1：  Projection@FS(S)  -> Mid@FS(S)
K2：  (Mid@FS(S), WDown@D) -> Y@D
```

这个实验主要验证：

- 三层 DP 的累计最优，而非逐 kernel 贪心；
- `Projection`、`Mid` 的 artifact 连续传递；
- `WDown` 作为初始 tensor 在 K2 才第一次被使用；
- 中间值保持在 RSRAM 是否优于两次写回 DRAM。

DP 正确性判据：DP 结果不得慢于人工 baseline；若选择同一路径，逐 kernel
cost、placement 和 artifact digest 必须一致。

## 实验 2：Residual Add + RMSNorm

来源：
`samples/glm_mla/residual_add_rmsnorm/residual_add_rmsnorm.py`。

原 sample 同时返回归一化输出和新的 residual。抽取为：

```python
new_residual = x + residual
out = rms_norm(new_residual, weight)
return out, new_residual
```

```mermaid
flowchart LR
    X["X[T,H]"] --> ADD["K0 Add"]
    R["Residual[T,H]"] --> ADD
    ADD --> NR["NewResidual[T,H]"]
    NR --> NORM["K1 RMSNorm"]
    W["Weight[H]"] --> NORM
    NORM --> O["Out[T,H]"]
    NR --> R_OUT["NewResidual graph output"]
```

建议 PT2 module：

```python
class ResidualNormBlock(torch.nn.Module):
    def forward(self, x, residual, weight):
        new_residual = x + residual
        inv = torch.rsqrt(new_residual.float().square().mean(-1, keepdim=True) + 1e-5)
        out = new_residual.float() * inv * weight.float()
        return out.to(x.dtype), new_residual
```

人工 baseline 从最保守的完整值开始：

```text
初态：X@D, Residual@D, Weight@D
K0：  (X@C, Residual@C) -> NewResidual@C
K1：  (NewResidual@C, Weight@C) -> Out@D
终态：Out@D, NewResidual@D
```

图输出要求 `NewResidual@D`，因此需要比较两个执行方法：

```mermaid
flowchart TB
    NR["NewResidual@C"] --> A["方法 A：K0 后立即 C→D"]
    NR --> B["方法 B：K1 消费后再 C→D"]
```

这个实验主要验证：

- 一个 tensor 同时是后续输入和 graph output 时的生命周期；
- 初始 `Weight` 在第二个 kernel 才加入当前输入组合；
- 多 graph output 的最终约束；
- 转换放在生产后还是最后一次消费后的成本差异。

## 实验 3：MLA Q/KV-A Projection

来源：
`samples/glm_mla/q_kv_a_projection/q_kv_a_projection.py`。

原 sample 做一次融合投影并产生三个逻辑输出。为了让边界明确，抽取为一个
GEMM 和一个无计算量的 typed split：

```mermaid
flowchart LR
    H["Hidden[T,H]"] --> GEMM["K0 Fused Projection"]
    W["Weight[Q+KV+R,H]"] --> GEMM
    GEMM --> P["Projected[T,Q+KV+R]"]
    P --> SPLIT["K1 Typed Split"]
    SPLIT --> Q["QLatent[T,Q]"]
    SPLIT --> KV["KVLatent[T,KV]"]
    SPLIT --> KR["KRoPE[T,R]"]
```

建议 PT2 module：

```python
class QKvAProjectionBlock(torch.nn.Module):
    def forward(self, hidden, weight):
        projected = hidden @ weight.T
        return torch.split(projected, (q_rank, kv_rank, rope_dim), dim=-1)
```

至少设计两条人工 baseline：

```text
Baseline A：Projected@D，三个输出都在 D
Baseline B：Projected@RS(T)，Q/KV/KRoPE 保持 RS(T)
```

这个实验主要验证：

- 一个 kernel 的多输出 frontier；
- 三个输出 placement 是否可以独立，而不是被错误要求为同一 class；
- 一个 producer artifact 如何证明多个 output custody；
- 多输出状态的笛卡尔积和状态合并。

当前 XPU evaluator 要求同一 kernel 的 output placement class 相同，因此
Baseline B 可以先验证同类输出；独立混合 placement 应作为已知能力缺口记录，
不能默认为非法数学图。

## 实验 4：CSA/QKV 显式 Reshard 压力案例

来源：
`samples/deepseek_v4/csa_qkv_planned/chain.py` 和 `transitions.py`。

这个 sample 已经手写了四个 placement transition，非常适合成为 optimizer 的
反向验证案例。原执行结构是：

```mermaid
flowchart LR
    X["X @ TR"] -. "tr_to_tc" .-> XTC["X @ TC"]
    XTC --> CSA["K0 CSA Projection"]
    CSA --> QRTH["QRaw @ TH"]
    QRTH -. "th_to_tr" .-> QRTR["QRaw @ TR"]
    QRTR -. "tr_to_th" .-> QRTH2["QRaw @ TH compute"]
    QRTH2 --> QKV["K1 QKV Norm/RoPE/Store"]
    QKV --> QTH["QReady @ TH"]
    QTH -. "th_to_tt" .-> QTT["QReady @ TT"]
```

其中实线的 `K0/K1` 是原始计算，虚线 transition 不应作为 optimizer 输入图中的
固定 kernel。实验应准备两条路径：

```text
手工 baseline：沿用 sample 中四个显式 transition
DP search：只输入 K0、K1、初始 placement 和最终 QReady@TT 约束
```

这个案例已有静态测量记录：

```text
handwritten total：187,283 cycles
planned total：    227,561 cycles
```

它是一个重要的负例：compute mapping 更快，不代表加入真实 trans 后 block 更快。
主要验证：

- DP 是否把 source→target trans 算入下一 kernel；
- 是否会因为低估 transition 错选 mapping；
- 多次 reshard 的 artifact 是否连续有效；
- optimizer 能否最终选择比“看起来更快的 compute mapping”更好的完整路径。

这个实验不适合第一批运行，因为当前 XPU 公共 placement contract 尚未覆盖这些
transition；应在实验 1、2、3 通过后再接入。

## 推荐执行顺序

```mermaid
flowchart LR
    E0["E0 MatMul→SiLU\n已通过"] --> E1["E1 Dense FFN\n线性三层"]
    E1 --> E2["E2 Residual+Norm\n旁路与双输出"]
    E2 --> E3["E3 Q/KV-A\n多输出 frontier"]
    E3 --> E4["E4 CSA/QKV\n多次 reshard"]
```

首批只转化并运行 E1、E2。E3 用于暴露多输出限制，E4 用于最终验证 trans 与
mapping 的联合成本。完整 attention、动态 MoE 和 16-kernel transformer block
暂不选用，因为它们同时引入 partial、动态路由、cache mutation 和大量未实现
placement contract，无法定位 DP 错误来自哪一层。

## 首次 XPU Whole-Program Baseline（2026-11-26）

三组 PT2 均使用原生 XPU whole-program 接口运行，不切 kernel、不执行 placement
DP。结果如下：

| Block | Operations | Parameters | core0 | batch-shard | query-shard |
|---|---:|---:|---:|---|---|
| MiniMax Dense FFN | 11 | 2 | 1891 ns | 不可行 | 不可行 |
| Residual Add + RMSNorm | 12 | 1 | 1077 ns | 不可行 | 不可行 |
| MLA Q/KV-A Projection | 4 | 1 | 592 ns | 不可行 | 不可行 |

具体拒绝边界：

- Dense FFN：`getitem/materialize -> clamp/map` 跨 execution group；
- ResidualNorm batch：ordinary ring 的原始 frame/extent/service 不一致；
- ResidualNorm query：cast output 不满足分片轴要求；
- Q/KV-A：`matmul/contract -> getitem/materialize` 跨 execution group。

Dense FFN 的 XPU importer 推荐在 `mul_2`（Down GEMM 之前）切分；另外两组没有
推荐 cut。当前数字只作为 XPU 原生 whole-program baseline：

```text
后续 fixed placement 计划和 DP 必须使用同一个 PT2、硬件和 scheduler；
只有在输出语义及最终 placement 一致时才可比较耗时。
```

## Optimizer Fixed-Placement Baseline（2026-11-26）

固定计划 runner 不进行 placement 搜索。第一组计划将每个 kernel 的所有输入和
输出都指定为 global DRAM：

| Block | Kernel 数 | 逐 kernel 全 DRAM 总时间 | whole-program core0 |
|---|---:|---:|---:|
| MiniMax Dense FFN | 11 | 2748 ns | 1891 ns |
| Residual Add + RMSNorm | 12 | 1512 ns | 1077 ns |
| MLA Q/KV-A Projection | 4 | 928 ns | 592 ns |

全 DRAM fixed baseline 比 whole-program 慢是预期行为：它强制每个 kernel 都形成
DRAM 边界，不能复用 whole-program 的内部 RSRAM custody。

第二组计划严格复现 TileLang sample 声明的 placement：

```text
MiniMax Dense FFN：所有 tensor 使用 full_shard(0,1)
ResidualNorm：     所有 tensor 使用 replicated()
Q/KV-A：           所有 tensor 使用 replicated()
```

三组均在 `kernel_0` 失败，诊断相同：

```text
exact row/col placement is encoded but current XPU mapping
does not yet expose a matching recipe contract
```

因此当前状态必须表述为：optimizer 可以完整接收人工 placement，adapter 也能无损
编码这些 placement；但 XPU 公共 mapping contract 尚不能为 `rsram_mesh`（包括
all-core replicated 和二维 full shard）构建真实 trans + compute schedule。这个
缺口解决前，不能声称已经得到 TileLang 原生 placement baseline 的 XPU 成本。
