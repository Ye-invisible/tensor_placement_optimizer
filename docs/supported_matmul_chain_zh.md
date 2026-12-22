# Supported Matmul Chain：XPU All-Core 能力案例

## 结构与 winner

`SupportedMatmulChain` 是 BF16 的三 kernel 链：`GEMM -> SiLU -> ReLU`。
它刻意避免 split、reshape、reduction 和多输出 materialize，因此每个 kernel 均落入当前
XPU all-core placed-block contract。

```mermaid
flowchart LR
    X["x: BF16 [64,32]\nall-core row shard"] --> K0["K0: GEMM\n[64,32] @ [32,128]"]
    W["projection weight: BF16 [32,128]\nall-core col shard"] --> K0
    K0 --> H["linear: BF16 [64,128]\nall-core full shard"]
    H --> K1["K1: SiLU\nsame-shape MAP"]
    K1 --> S["silu: BF16 [64,128]\nall-core full shard"]
    S --> K2["K2: ReLU\nsame-shape MAP"]
    K2 --> Y["relu: BF16 [64,128]\nall-core full shard"]
```

在 `distributed + preplaced + retain + per-operation + exact` 下，XPU winner 为：

| kernel | 输入 placement | 输出 placement | XPU simulated latency |
|---|---|---|---:|
| K0 GEMM | x row-shard；W col-shard | linear full-shard | 135 ns |
| K1 SiLU | linear full-shard | silu full-shard | 18 ns |
| K2 ReLU | silu full-shard | relu full-shard | 7 ns |
| 合计 |  |  | **160 ns** |

该结果只用于选出 gem5 路径，不与 gem5 cycles 换算或求 speedup。

## gem5 比较集合

gem5 必须在一个 device-resident stream 内执行 GEMM、SiLU、ReLU 及必要 transition，
只在最后同步并回传 `relu` 做数值对照。待运行的四条路径为：

| ID | X placement | W placement | GEMM delivery | 中间/输出 placement |
|---|---|---|---|---|
| winner / EE | row-shard | col-shard | 无额外 all-gather | full-shard |
| II | full-shard | full-shard | X/W 内部 all-gather | full-shard |
| IE | full-shard | col-shard | X 内部 all-gather | full-shard |
| EI | row-shard | full-shard | W 内部 all-gather | full-shard |

TileLang GEMM 的四种供数实现复用
`tilelang-samples/samples/placement_optimizer_blocks/gemm_allgather_strategies.py`。
同 shape SiLU/ReLU 与 block runner 必须新增后再报告 gem5 cycles。
