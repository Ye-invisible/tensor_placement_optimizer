# 基于 Kernel Domain 的 Placement DP

## 目标

DP 核心只解决跨 kernel 的 placement 选择，不依赖 XPU、recipe 或
`mapping_mode`。

搜索空间的基本单位不是独立 tensor placement，而是一个 kernel domain
binding 推导出的联合 transition：

```text
physical axis -> kernel domain axis
                    ↓
         所有输入和输出 tensor placement
```

## Kernel 语义

以 MatMul 为例：

```text
Y[M,N] = sum_K X[M,K] * W[K,N]
```

表示为：

```text
Domain axes:
  M parallel
  N parallel
  K reduction

Tensor access:
  X: M -> M, K -> K
  W: K -> K, N -> N
  Y: M -> M, N -> N
```

## Transition 推导

若选择：

```text
row -> M
col -> N
```

则一次性推导：

```text
required inputs:
  X: row -> M
  W: col -> N

produced outputs:
  Y: row -> M, col -> N
```

若选择：

```text
row -> K
```

则推导：

```text
required inputs:
  X: row -> K
  W: row -> K

produced outputs:
  Y: partial sum:row
```

多个 physical axes 可以绑定同一个 domain axis。例如：

```text
row -> M
col -> M
```

表示 row/col 坐标按照声明的 linearization 共同切分 M。

## DP 状态

状态只包含当前边界仍然 live 的 tensor placement：

```python
State = tuple[(tensor_id, Placement), ...]
```

每个 kernel 的状态转移为：

```text
当前 live state
  -> 枚举 KernelDomain binding
  -> 得到 PlacementTransition
  -> 对 required_inputs 计 preparation/转换 cost
  -> 对 kernel transition 计执行 cost
  -> 写入 produced_outputs
  -> 删除到达 last-use 的 tensor
  -> 合并未来可观察状态相同的 labels
```

相同状态只保留累计 cost 最低的 label。

## 当前参考实现

核心实现：

- `domain.py`：domain、tensor access、联合 transition 推导；
- `optimizer.py`：live-state DP；
- `backends/domain_analytical.py`：不依赖硬件的确定性参考 cost model；
- `tests/test_domain_dp.py`：MatMul 投影、reduction partial 和全局 DP。

参考实现已经验证：

- `row -> M, col -> N` 的联合输入输出投影；
- `row -> K` 自动产生 partial sum output；
- `row -> M, col -> M` 的共同线性切分；
- DP 会考虑后续转换费用，而不是逐 kernel 贪心。

## 后续范围

纯 optimizer 仍需逐步加入：

- physical mesh extent 和整除/尾块规则；
- memory residency 搜索；
- local format；
- partial 的合法消费者和显式 reduction transition；
- alias/in-place/multi-output 约束；
- placement canonicalization；
- Pareto、beam、lower-bound 和状态预算。

这些能力应先在 analytical reference backend 中验证，再接任何实际硬件
cost model。
