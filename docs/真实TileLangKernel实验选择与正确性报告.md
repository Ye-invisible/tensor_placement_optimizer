# 真实 TileLang kernel 实验选择与正确性报告

## 结论

建议以 **MLA Q/KV-A Projection** 作为论文/答辩中的主优化案例，以
**Projection → Residual RMSNorm → Projection** 作为端到端来源与语义正确性的主案例，
并以 **MiniMax Dense FFN** 作为三阶段留驻的补充压力案例。这样选择不是因为它们名称上
“像真实模型”，而是因为三者共同覆盖了 placement optimizer 真正需要证明的三件事：

1. 输入确实来自版本固定的 TileLang kernel；
2. 转为 PT2 后的数值语义已经做过 eager/export/reload 对照；
3. 至少一个案例在同一 XPU 模拟口径、相同切分下，显示出由中间 tensor 留驻造成的可量化收益。

其中 MLA 案例已经满足第 3 点：DRAM-only 为 **1123 ns**，exact DP 在 `core0` 域为
**875 ns**，少 **248 ns（22.1%）**。这个结论只在 A4E XPU 模拟器、给定 PT2、两段
切分和该 placement domain 内成立；它不是 TileLang/gem5 上的端到端实测 speedup。

## 选择范围与证据等级

| 角色 | 案例 | TileLang 来源 | 已有最强证据 | 是否适合报优化收益 |
|---|---|---|---|---|
| 主优化案例 | MLA Q/KV-A Projection | `samples/glm_mla/q_kv_a_projection/q_kv_a_projection.py` | PT2 round-trip；XPU exact 的 DRAM/core0 成对结果 | 是 |
| 主正确性案例 | Projection/Norm/Projection | `samples/placement_optimizer_blocks/projection_norm_projection.py` | 三个原始 TileLang launch 的 gem5 baseline（51038 cycles）；PT2 round-trip | 暂不适合 |
| 补充压力案例 | MiniMax Dense FFN | `samples/minimax_m3/dense_ffn/dense_ffn_tilelang.py` | PT2 round-trip；三段 core0 可行路径 | 作为留驻/可行性例，不单独报 speedup |

三份源文件、sha256、输入输出 shape、PT2 sha256 均固定在
[`tilelang_pt2_suite.json`](../artifacts/tilelang-pt2-suite/tilelang_pt2_suite.json)。来源仓库 revision 为
`1008353c3a284b94a0af263ffb86a7fb9a8c3c86`。前两个重建案例是**经审计的语义适配**，
并非声称存在任意 TileLang 到 PT2 的自动转换器；Projection/Norm/Projection 还保留了
原始 TileLang launch placement 和 gem5 记录。

## TileLang 原型 baseline 清单

每个 PT2 语义适配案例都应回链到一个具体 TileLang 原型；但“存在 TileLang 原型”、
“可在 gem5 上运行”以及“可与 optimizer 的分段路径公平比较”是不同等级的证据。

| 案例 | TileLang 原型 | 当前可执行 baseline | 限制 |
|---|---|---|---|
| MLA Q/KV-A Projection | `samples/glm_mla/q_kv_a_projection/q_kv_a_projection.py` | 前端与 SunMMIO codegen 测试 | 尚无可运行 gem5 baseline：A4E SUVM lowering 拒绝 padded output 的 `copy_async.config` address materialization；对应 gem5 runner 保留为 strict xfail 回归。 |
| Projection → RMSNorm → Projection | `samples/placement_optimizer_blocks/projection_norm_projection.py` | 完整 device-resident block runner，含显式 transition | 固定无转换路径的旧三段 cycle 求和只能作 compute reference；改变 placement 时必须使用 block runner。 |
| MiniMax Dense FFN | `samples/minimax_m3/dense_ffn/dense_ffn_tilelang.py` | 原始 fused FFN 的 SunMMIO device smoke | fused 原型内部产生 `mid` 并消费它，不等价于 optimizer 的三段外显边界；可作原实现正确性 baseline，不能直接作三段 placement speedup baseline。 |

当前环境已复跑 MiniMax fused 原型的 device smoke（通过，数值校验通过）。MLA 的
strict-xfail runner 位于 `samples/glm_mla/q_kv_a_projection/test_q_kv_a_projection_gem5.py`；
待后端修复后，它将自动转为需要更新预期的可运行 baseline，而不是静默跳过。

## 为什么 MLA 是主优化案例

MLA 的中间 `matmul` 同时连接一次投影和一次 typed split，既短到可以 exact search，
又不是人为构造的玩具 DAG。它还产生三个最终输出，能检验 optimizer 是否正确携带一个
producer 的 custody/artifact 到多输出边界。

```mermaid
flowchart LR
    H["hidden: BF16 [32,128] @ DRAM"] --> K0["K0: fused projection"]
    W["p_weight @ DRAM"] --> K0
    K0 --> P["matmul: BF16 [32,96]"]
    P --> K1["K1: typed split"]
    K1 --> Q["q_latent: [32,32] @ DRAM"]
    K1 --> KV["kv_latent: [32,32] @ DRAM"]
    K1 --> R["k_rope: [32,32] @ DRAM"]
```

比较必须固定以下条件：相同 PT2、A4E、两段分组（`matmul/contract` 为第一段，三个
`getitem` 为第二段）、exact DP、最终三个输出均回到 DRAM。唯一变化是可选 placement：

```mermaid
flowchart TB
    subgraph A["基线：dram-only"]
      A0["K0: 708 ns\nmatmul @ DRAM"] --> A1["K1: 415 ns\n三个输出 @ DRAM"]
      A0 --> AT["合计 1123 ns"]
      A1 --> AT
    end
    subgraph B["优化：core0 exact DP"]
      B0["K0: 635 ns\nmatmul @ core0 RSRAM"] --> B1["K1: 240 ns\n三个输出 @ DRAM"]
      B0 --> BT["合计 875 ns"]
      B1 --> BT
    end
```

| 配置 | K0 | K1 | 总时延 | 相对 DRAM-only |
|---|---:|---:|---:|---:|
| `dram-only` | 708 ns | 415 ns | 1123 ns | 1.000x |
| `core0` exact DP | 635 ns | 240 ns | 875 ns | 0.779x（-22.1%） |

结果来自
[`mla-q-kv-a-projection-grouped-dram-only.json`](../artifacts/xpu-experiments/mla-q-kv-a-projection-grouped-dram-only.json)
和
[`mla-q-kv-a-projection-grouped-core0.json`](../artifacts/xpu-experiments/mla-q-kv-a-projection-grouped-core0.json)。
优化运行评估了 8 个输入组合、产生 32 个可行候选、合并 8 个等价状态；一条候选因
`new_dram_input_materialization` 不可行而被拒绝。这是 placement/custody 约束实际参与
决策的证据，不是只把 tensor label 改名。

## 为什么 Projection/Norm/Projection 是主正确性案例

该案例是目前证据链最完整的真实三-launch TileLang block。原 baseline 的三段
placement 都已审计：`projected` 和 `normalized` 均以 `ZZ` layout 保持在
`(row=T, col=C_MID)`；`new_residual` 是同时作为最终输出和后续活跃值的分支。

```mermaid
flowchart LR
    X["x [128,512]"] --> P0["Launch 1\nprojection_in\n18320 gem5 cycles"]
    W0["w0"] --> P0
    P0 --> P["projected @ ZZ(T,C_MID)"]
    P --> N["Launch 2\nresidual_rmsnorm\n14398 gem5 cycles"]
    RES["residual"] --> N
    G["gamma @ ND replicated"] --> N
    N --> NR["new_residual @ ZZ(T,C_MID)\nfinal output"]
    N --> Z["normalized @ ZZ(T,C_MID)"]
    Z --> P1["Launch 3\nprojection_out\n18320 gem5 cycles"]
    W1["w1"] --> P1
    P1 --> Y["output @ ZZ(T,C_OUT)"]
```

这条案例应报告为“真实 TileLang placement baseline 与 PT2 语义桥接已验证”，而不是
“优化器已在它上面取得加速”。已有 gem5 总计 **51038 cycles**，详见
[`tilelang_projection_norm_projection.tilelang-baseline.json`](../artifacts/tilelang_projection_norm_projection.tilelang-baseline.json)。
另有历史 DRAM-only PT2/XPU 链路结果：18 个 importer stage、18 次全可行 cost query、
`14605 ns`；它可作为通路 baseline，但与 gem5 cycles 不可相除。

当前不将它纳入 placement speedup 表，原因是 RMSNorm 的显式 BF16/FP32 PT2 展开为
18 个 stage，现有每-operation 切分遇到 terminal materialization / online DRAM
materialization contract 限制。这个失败是当前 integration capability gap，不是数学
语义不正确，也不应被隐藏成负性能结果。

## MiniMax Dense FFN：补充的三段留驻压力案例

它覆盖“晚使用权重”和连续两个中间边界，适合验证 DP 没有把每一个 kernel 单独贪心。

```mermaid
flowchart LR
    X["x [32,128] @ DRAM"] --> K0["K0: gate/up GEMM"]
    WG["w_gate_up @ DRAM"] --> K0
    K0 --> P["projection @ core0 RSRAM"]
    P --> K1["K1: clipped SwiGLU"]
    K1 --> M["mid @ core0 RSRAM"]
    M --> K2["K2: down GEMM"]
    WD["w_down（在 K2 才首次使用）@ DRAM"] --> K2
    K2 --> Y["y @ DRAM"]
```

保存的 core0 exact 路径为 `980 + 500 + 485 = 1965 ns`，两个中间 tensor 均留在
core0 RSRAM；10 个组合中 7 个可行，合并了 3 个状态。见
[`minimax-dense-ffn-a4e-core0-grouped3.json`](../artifacts/xpu-experiments/minimax-dense-ffn-a4e-core0-grouped3.json)。
由于目前没有与此**完全相同三段切分和终态约束**的 DRAM-only 配对文件，本报告不从
1965 ns 推导百分比收益。

## 正确性闭环与复现实验

```mermaid
flowchart TD
    S["固定 TileLang source revision + hash"] --> E["审计语义适配并导出 PT2"]
    E --> V["eager 输出 = export/reload 输出"]
    V --> B["固定 DRAM-only baseline"]
    B --> D["exact DP 搜索 placement/custody"]
    D --> C["逐段检查 placement、artifact 和最终输出约束"]
    C --> R["仅在同一计时域内比较 latency"]
```

本次已执行的 PT2 语义回归为：

```bash
cd /home/yesimeng/tensor_placement_optimizer
.venv-pt2/bin/python -m unittest \
  tests.test_real_block_pt2_exports \
  tests.test_tilelang_projection_norm_projection -v
```

结果为 `Ran 2 tests ... OK`。资产完整性可复查：

```bash
.venv-pt2/bin/python scripts/check_real_workload_matrix.py \
  --output /tmp/real-workload-inventory.json
```

后续正式实验应对每一个“DRAM vs 优化”对固定 PT2 sha256、XPU revision、分段规则、
初末 placement 约束和随机输入 seed；先作数值等价检查，再比较 latency。对于小域案例，
还应让 exact DP 与独立 exhaustive enumeration 一致；beam 只能作为近似搜索报告。

## 不应做的表述

- 不把 `51038 gem5 cycles` 与 `875/1123/14605 ns` 直接计算 speedup：计时器、lowering 和边界不同。
- 不称前三个适配案例为“自动从 TileLang 编译得到 PT2”；它们是有来源 hash 的人工审计语义重建。
- 不把 Projection/Norm/Projection 当前 18-stage full search 的 contract 限制写成优化失败。
- 不用 MiniMax 的单侧 `1965 ns` 宣称相对提升；必须补齐同切分的 DRAM-only 对照。

因此，当前最稳妥的主张是：优化器已在真实 TileLang 源语义的 MLA 子图上，以 exact
DP 选择中间 `matmul@core0 RSRAM`，并在可复现的 XPU 模拟口径下比 DRAM-only 低 22.1%；
Projection/Norm/Projection 则证明了三个真实 launch、原始 placement 与 PT2 语义之间的
可审计连接。
