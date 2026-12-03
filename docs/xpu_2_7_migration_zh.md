# XPU 2.7.0 Placed-Block API 迁移

## 版本

本 DAG 实验分支将 XPU 子模块固定在未修改的团队试用版本
`teams/milestone@10af8df5694d511dd6c5eed4d4e2bb9c2b527989`。它不是稳定 release。
本项目不携带 XPU 本地补丁；稳定 `main` 仍固定在正式 `v2.7.0`。

## 新调用链

```text
PT2
  -> XPU semantic partition
  -> standalone placed-block semantic normalization
  -> open_placed_block once per kernel
  -> session.evaluate for every fixed placement request
  -> PlacedBlockCostResult.next_inventory
  -> physical DP state and opaque custody
```

真实 XPU 后端现在与 mimic 使用相同的 session 形状。每个 kernel 只打开一次 session，
每个 DP transition 传入完整 live inventory、requested inputs 和 requested outputs。
XPU 返回的完整 next_inventory 作为不透明后端状态进入下一层 DP，包括原 source copy
和 retained:name 新副本。死亡逻辑值的全部 materialization 由 DP 按 liveness 删除。

初始外部库存由 `XpuBackendConfig.base_alignment_bytes` 声明，当前实验默认 64B。
这是一项运行时库存保证。若真实输入没有 64B 保证，调用方必须修改该配置。

## 2.7.0 能力边界

公共 API 已支持真实 inventory、custody 数据结构、联合搬运与计算 makespan、证据摘要
和完整 metrics。单 block 的矩阵与点算请求已经验证。

2.7.0 文档明确说明二维矩阵 placement 可以表达，但自动 SUMMA 尚未暴露。单核 matrix
支持 DRAM/core0 输入转换和 DRAM/core0 输出，pointwise 也支持单核 DRAM/core0 与
保持相同分解的 all-core 路径。Provider 将所有可编码边界直接交给 XPU 公共接口判定。
public latency 为浮点 ns，optimizer 向上取整到整数 ns。

完整 live side inventory 与某些 core0 terminal output 组合仍会触发 XPU 内部
terminal materializations do not reach final program。这些候选被单独隔离并计数，
因此当前结果是成功候选中的 best-known cost，不具备完整 XPU 候选集的最优性声明。
搜索空间和 XPU 构建的详细审计见 search_space_xpu_2_7_audit_zh.md。

这些限制意味着 2.6.6 私有 adapter 的 `645 ns -> 431 ns` 结果不能直接沿用。2.7.0
公共路径必须重新生成全部实验结果。

## 验证

```bash
.venv-pt2/bin/python -m unittest tests.test_xpu_placed_block -v

.venv-pt2/bin/python scripts/run_physical_pt2_experiment.py \
  artifacts/tiny_linear_chain.pt2 \
  --placement-set full \
  --output /tmp/xpu270-linear.json
```

单 block、跨 block custody 和两段 physical DP 已在未修改的 XPU 公共接口上闭环。
Projection/Norm/Projection 的 18-stage 路径仍受 pointwise DRAM terminal-custody 问题
和 graph-output publish 粒度影响，不能报告完整端到端 XPU 数值。

## 容量下界剪枝

物理 DP 在调用 XPU scheduler 前检查候选的逐存储域容量下界。下界包括当前 live
resident、输入 placement 转换产生的新副本、非矩阵输出 resident，以及 contraction
公共路径所需的 DRAM 输入 staging、计算输出缓冲和 FP32 accumulator。超过 domain
容量的候选直接返回 infeasible，XPU 仍对通过下界的候选执行精确生命周期与容量校验。

Projection/Norm/Projection 的 18-stage 细粒度路径中，最终 projection 的部分候选得到：

```text
core0-rsram lower bound = 1,179,648 bytes
core0-rsram capacity    = 1,048,576 bytes
```

因此该候选在进入 XPU scheduler 前被剪枝。结构化结果记录在
`artifacts/xpu-experiments/projection_norm_projection-a4e-core0.json`。
