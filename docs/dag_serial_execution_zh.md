# DAG 稳定拓扑排序与串行 Placement DP

## 范围

本版本允许 OptimizationProblem.kernels 以任意顺序提供一个无环 kernel 图。Optimizer
在 placement 搜索前根据 tensor producer/consumer 关系建立 DAG，并生成一个稳定拓扑序。

本版本不支持 kernel 间并行，不搜索不同拓扑顺序。所有 kernel 仍串行执行，总代价是
拓扑序上每个 backend makespan 的总和。

## 排序规则

1. Graph inputs 在开始时可用。
2. 每个非 graph-input tensor 必须有且只有一个 producer。
3. Kernel 的所有输入 producer 完成后，该 kernel 进入 ready set。
4. Ready set 中有多个 kernel 时，选择它们在原始 kernel 列表中位置最早的一个。
5. 重复直到所有 kernel 都已排序。

因此同一个输入问题总会生成确定的串行顺序。原始列表只用于打破多个 ready kernel 的
平局，不需要本身满足拓扑顺序。

## 错误

以下问题在调用 backend 前失败：

- Kernel ID 重复。
- Tensor 或 graph input 未声明。
- 一个 tensor 有多个 producer。
- Kernel 读取既不是 graph input、也没有 producer 的 tensor。
- Kernel 覆盖 graph input。
- 图中存在环。

## Placement 和 Liveness

拓扑排序完成后，现有 placement DP 不变。它按照排序后的 kernel 序列维护全部 live
tensor inventory。Fanout tensor 会保留到最后一个 consumer 执行完成，join kernel 只有
在所有 producer 都已排序到前面时才执行。

Diamond DAG 示例：

    root -> left  -> join
         -> right -> join

如果原始声明顺序为 join, right, root, left，稳定拓扑序为：

    root, right, left, join

right 和 left 同时 ready，但仍按原声明顺序串行执行。

## 后续扩展

Kernel 间并行需要把 ready set、running kernels、资源占用和独立完成事件加入状态。本版
刻意不引入这些语义。若后续允许并行，应由共享资源 scheduler 返回联合 makespan，不能
简单地对 ready kernels 取 max。
