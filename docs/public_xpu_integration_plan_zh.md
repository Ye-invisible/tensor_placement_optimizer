# 与当前 XPU 公共接口的协作接入方案

2026-11-27更新：XPU侧已在2.7开发提交 `7bd5d3ea7` 补齐实际 `base_alignment_bytes`、custody不可升级验证、完整 `session.request_signature` 成本身份、原准备/排程缓存复用及实际 `metrics.timing_summary` 来源/回退。新本地候选 `0441abfe55bc` 已包外两卡冷热验收，尚未发布。A4E片上/DRAM串行306.25/540.625ns，A4S255/352.5ns，两卡热准备/排程均5/5命中。下方首批A4S拒绝属于旧1d3b候选历史，不作为新接口当前失败。示例现在明确64B来源并支持`--cache-directory`；不改现有默认optimizer CLI/DP，完整迁移仍按后续批次。二维矩阵自动SUMMA仍明确unsupported。

审阅基线：optimizer `94f66e2c76c4db3fc41bf9a59db64505d56e3478`；XPU 开发来源 `2acb5296a`，实际安装验证为其本地 2.7.0 候选。本文及配套 client/example 是第一批草稿，不代表现有 optimizer CLI 已完成迁移，也不更新 vendored simulator。

## 交互边界

Optimizer 负责合法块边界、placement 域、完整存活集、DP 合并与预算。XPU 负责块内 implementation、搬运、资源竞争、容量、计时与真实结束库存。外部不生成 PhysicalTask、复制 Tensor/Vector 成本或实现第二套硬件排程器。

```mermaid
flowchart LR
    PT[PT2 原计算] --> I[XPU 导入与已有分块]
    I --> S[每个块只打开一次 session]
    D[Optimizer 当前库存与 placement 候选] --> S
    S --> X[XPU 原实施与联合排程]
    X --> R[实际结束库存 / custody / makespan / 证据]
    R --> DP[Optimizer liveness / DP 合并]
    DP --> D
```

首选同一 Python 进程调用 `open_placed_block(...).evaluate(...)`。当前 custody 是进程内对象，JSON 只记录签名，不能序列化后当成可执行来源。暂不新建 HTTP 服务、跨进程 custody 存储或修改普通 `xroof torch run`。

## 请求与结果

- `source_inventory` 是全部实际存活库存，包括当前块不读的 residual/其他副本；参数和动态输入的真实来源保持。
- `requested_inputs` 是本次希望消费的边界，不等于数据已经在那里；搬运必须进入本块同一次排程。
- `requested_outputs=None` 在当前 XPU v1 只返回一个自然完整状态；不代表已经枚举所有输出 frontier 或所有实施。
- 下一步直接传递 `next_inventory` 及 opaque custody，并按真实 last-use 释放条目。不能仅把 `retained_inputs` 覆盖原 placement，从而丢掉仍占容量的旧副本。
- `latency_ns` 保留有限小数/有理数，不逐块取整为整数 ns。展示或导出时再按公开格式转换。
- `state_signature` 描述完整库存等价性；`evidence_digest` 记录成本证据。两者不能互相替代。
- Invalid request 应修请求；unsupported 可跳过；确认的 infeasible 可剪枝；内部异常保留原请求并向上抛出。预算耗尽、贪心未找到方案不能标为硬件不可行。
- `global DRAM` 按当前 XPU 合同指 core0 的 DRAM 域，不是免费分发到所有核。

跨块总成本只有在固定顺序、完整输出屏障、没有跨块重叠时才能累加。块内搬运与计算使用联合 makespan。跨层仍按现有约定经 DRAM，不自动启用跨层 SRAM 驻留。KDA/MLA 等明确优化区域可另作为完整块比较。

## 当前实现与合同的具体差距

| 项 | 当前证据 | 接入前处理 |
|---|---|---|
| 版本与安装 | `XpuBackendConfig.validate` 锁定 `2a6d3a74`、检查 Git 工作树；新来源实际被拒。只接受 A4E | 生产适配使用安装包的公共 API；版本/源码摘要留档。旧 pin 仅保留为历史复现，不偷偷改常量继续调用旧私有 API |
| CLI 参数 | schema-v2 分支不使用 `--backend/--hardware`；dispatch-only probe 传 A4S/analytical 仍进入文档的 A4E/XPU session | 明确优先级：显式 CLI 覆盖，未传用文档；冲突或不支持字段报错。输出 effective request |
| 搜索配置 | `request.search`、`runtime_boundary` 未接入 session 的实际问题构造；后者仍硬写 DRAM 入口/出口 | 将 beam width、初始库存和最终约束真正传入；未实现的字段显式拒绝，不能只完成 YAML 解析 |
| 实际 DP 路径 | CLI 的 `session.optimize` 仍调用旧 `optimizer.optimize`；新 physical DP 只在独立入口/实验中使用 | 选定一条生产路径，避免同一命令看似 physical DP 实际跑旧路径 |
| 普通 PT2 | 真实 session 的 shapes 仍要求 extra metadata 或 advanced；mimic 样例对自然 PT2 的支持不等于真实 CLI 支持 | 复用 XPU 静态输入元数据/inspect；动态输入才要求显式 shape，不另写 ATen importer |
| 时延类型 | physical DP 严格要求 `type(latency_ns) is int`；1.25 ns 合成成本被拒。当前 XPU 公共 API 返回浮点 ns | 接受有限非负小数或内部 Fraction；禁逐段 int 截断 |
| 全部库存与容量 | physical adapter 只将 kernel inputs 的 artifacts 传给成本；`validate_live_state` 只做 artifact 类型检查 | 将旁路库存也交给同次 XPU 排程；多副本用真实库存条目保留，不依赖单张量容量过滤 |
| 缓存 | 旧 query key 只含本块输入与旧 artifact；custody 使用旧 `.cache_key` | 用当前 `.signature`/完整库存签名；键还须含块、shape/dtype、硬件、实施与 Vector 来源/数据版本。client identity 本身不是成本 cache key |
| 错误分类 | whole program 和 segment 捕获所有 Exception；evaluator 也会吞 ContractViolation | 只捕获明确 unsupported/infeasible；真实实现错误终止该请求，不伪装成差候选 |
| 能力范围 | 当前公共接口的二维矩阵自动 SUMMA、任意输出重分片、partial/mutation 仍未开放；当前每请求 deterministic-v1/一个候选 | 准确报告范围，不能把自然单状态称最优输出 frontier。内部 WS/SUMMA 候选沿 XPU 现有 owner 补，不让外部抄硬件逻辑 |
| A4S 来源对齐 | 小实跑在普通矩阵前被拒：外部库存 `alignment=None`，所选通路需要64B。公共 SourceInventoryEntry 尚无对齐声明入口 | XPU 侧最小补 `base_alignment_bytes` 等实际需要的库存属性并验证 custody 不能升级；不在 optimizer 私改任务或默认虚构64B对齐 |

A4S 这次错误是请求/接口证据不足，不是已证明芯片无法执行。新增对齐字段应由 XPU owner 审阅；第一批不改当前候选的硬件、费用或 Vector。

## 值得借鉴的设计

1. **两级搜索职责**：外层管跨块长期 placement，内层管 compute mapping 与 delivery；不能要求所有 SUMMA panel 先完整 materialize 才允许流水。
2. **完整状态的 DP 合并**：相同 shape/placement 不足以合并；值版本、真实 custody、旁路活跃库存都影响后续容量与成本。可复用 XPU 已有 state signature，避免拿整个执行历史当等价键导致状态爆炸。
3. **局部慢、全局快的候选保留**：不要只保留本块最小时延；多花一次准备而节省后续重复装载可能更好。只对同一完整结束状态保留低成本标签。
4. **按需枚举与显式近似**：不提前构造所有张量域的笛卡尔积；只枚举当前块需要的候选。exact 只对声明空间及固定顺序成立；beam 显示剪枝数，不称全局最优。使用贪心成本本身也不等于块内最优。
5. **独立 brute-force oracle / mimic 测试**：小状态空间用穷举核对 DP、custody 失效和分支重放，比每次跑真实大模型更适合防算法回归。mimic 数值不用于硬件校准。
6. **Whole-block 基线与固定计划回放**：在同一计算、库存、硬件和计时来源下比较；切块会消除跨块重叠，不能将不同范围的局部成本和直接称整图收益。

## 分批共同开发

| 批次 | Optimizer 侧 | XPU 侧 | 关闭条件 |
|---|---|---|---|
| 1：本草稿 | `public_api.py` 单点加载安装包，新增实际小 handoff example，保留现有默认 CLI | 复用现有公共 API，无生产修改 | 6项 client 检查；A4E真实 session/custody/旁路库存/分支重放；A4S真实错误保留 |
| 2：正式 bridge | full inventory 与多副本状态、分数时延、typed errors、CLI 配置实际接线；不再从通用模块触碰私有 mapper | 给实际缺少的外部库存对齐增加最小声明；在现有 metrics 中复用实际计时来源摘要 | CLI effective request、残差容量反例、冷热键隔离、typed failure、自然 PT2、两块固定回放 |
| 3：Tensor 候选 | 外层仅提交 placement/搜索预算，报告已搜索空间 | 固定边界下沿既有 implementation owner 比较有限 WS/SUMMA/分块方案 | 小形状 Dense→SiLU→Dense、row→col 重分片及多旁路库存，完整返回与联合容量；不重旧大模型 |
| 4：稳定协作 | 固定逻辑计划和来源摘要，可从头重新生成 custody；不把签名 JSON 当可续跑句柄 | 版本化公共合同及随包例子 | 安装 wheel、同源同配置成本一致、改变来源/硬件/库存正常 miss；升级差异明确 |

标准 A4S 的合法路线与 A4S-WS 的实验裁剪必须按真实硬件分开。Vector 保持当前 LLVM-MCA 查表/插值与来源分档，显式 OPC 回退；不能为了恢复旧结果替换计时模型。当前 API 只有 timing_coverage 分类，不足以单独证明所选表和实际回退，后续复用既有 timing summary，不重新推断。

每批独立分支和 PR：先评审合同/最小例子，再接默认 CLI。报告标明已执行、静态发现和未支持范围。source pin 更新不能代替接口验收；不将本接入工程强行加入已冻结的 XPU 发布候选。

## 本批真实验证

`examples/run_public_xpu_handoff.py` 使用安装的 XPU 2.7.0，通过公共接口现场导出 BF16 `[2,32]@[32,64]` 与 SiLU `[2,64]`，保留全部旁路库存，未导入 compiler/scheduler 私有类型。

| 硬件 | 片上交接串行总时延 | 经DRAM交接串行总时延 | 结果 |
|---|---:|---:|---|
| A4E | 306.25ns | 540.625ns | 实际通过，重复消费的签名/时延相同 |
| A4S | — | — | 实际64B来源对齐缺口；不虚填成本 |

这些是有限模拟结果，不是新校准或完整网络加速。client 的6项测试通过；原 physical DP/mimic/request 的22项中21过，1项是macOS `/tmp`解析为`/private/tmp`导致测试路径常量不一致，原失败保留；把预期路径也按原合同 resolve 后，该原失败单项实际通过，生产解析逻辑未改。普通 analytical CLI 可运行；完整新版 XPU CLI 尚未迁移，不能宣称已打通。
