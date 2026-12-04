# XPU issue 跟踪，2026-12-04

本次查询该项目全部 issue 列表（首100条覆盖返回列表），当前账户 ZoeyYe 的既有问题为 #25。相关其他作者 issue 作为上下文阅读，未修改其状态。

- 新接口 [#48](https://gitlab.sunmmio.com:6226/ElisonZhang/xpu-simulator/-/work_items/48) 已创建。正文存放在 xpu_transition_preselection_issue.md。
- 原功能需求 [#25 更新回复](https://gitlab.sunmmio.com:6226/ElisonZhang/xpu-simulator/-/work_items/25#note_189955) 已发布，继续开放。正文存放在 xpu_issue25_followup_20261204.md。

| 团队提交 | 维护者说明 | 调用方验证状态 |
| --- | --- | --- |
| e40810d40 | 固定full-K局部方法比较和完整状态frontier | 已读维护者验收；83f试验包含此代码，但未独立完成所有candidate/frontier验收 |
| 83f659d1f | 普通grid SUMMA真实member_regions返回 | 已执行两个上游A4E用例 |
| e9563b0dd | identity输入K分片grid、自然输出和custody | 待复测 |
| ac378e6d8 | 同区域跨层COPY、端口frame绑定、evaluate候选预算 | 待复测 |

后续适配重点是显式处理max_candidates（默认32，None全枚举）和metrics.search，不将PlacementSearchBudgetExhausted判为硬件不可行。改变分片范围的reshard、storage-view alias及其余geometry支持边界继续跟踪#25。当前正式优化器仍固定10af8df5694d，本次只创建/更新issue和记录，没有完成新版本升级或复测。
