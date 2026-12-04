已核对今天的两条接续回复，更新调用方跟踪状态，并关联独立的转换成本预选需求 #48。

维护者已交付的范围按回复记录如下，调用方尚未对这两版做验收复测。

- `e40810d40` 已交付固定 full-K M/N geometry 下的局部 implementation 比较、自然 output/完整 inventory frontier，以及候选错误分类。因此早期评论中“候选比较/frontier 尚未交付”已经过时，应以本条范围和维护者后续说明为准。
- `83f659d1f` 普通 grid 的 SUMMA member_regions 前置能力，调用方已在冻结该提交的试验树上执行 A4E BF16/片上/KN/单窗口及 FP32/DRAM/NK/双窗口两个上游原始验收函数，32份初始库存、16份返回区域及字节/几何断言通过。结果分别为1696.875 ns/672 tasks、3851.5625 ns/1328 tasks，仅作为这两个普通 grid 用例的验证。
- 按 note189365，`e9563b0dd` 已补 identity 输入下实际4×4 K分片 grid、自然返回与 custody。按 note189575，`ac378e6d8` 已补同分片范围跨层 COPY 的真实 WRITE/来源收据、跨块端口 frame 绑定及候选预算。这两项晚于我们的83f试验；不能继续把“placed-block K分片全部未接通”当作当前团队版本结论，也不能把维护者验收冒充调用方已经复测。

调用方下一轮验收应冻结新 revision，并显式记录 `max_candidates`。预算32的成功只代表该已检查集合中的结果；用于有限全集最优性对照时传 `None`，记录 attempted/declared_candidates/truncated/stop_reason，预算耗尽不归类为硬件不可行。

建议本 issue 继续开放，待核对改变分片范围的 reshard、初始 storage-view alias，以及早期需求中其余 geometry/full-K grid 候选的确切支持范围。请以最新文档明确哪些已覆盖、哪些仍待接续；本条不申请关闭 issue。

新建 #48 只讨论便宜的 source_inventory→requested_inputs 转换成本下界预选。identity 且库存合同满足时转换为零；完整计算与联合时延继续由现有 evaluate 提供，不要求在本 issue 中另加计算/转换独立调度框架。

另已在83f试验中验证若干真实缩小 PT2：residual norm 与Q/KV整块可求值；FP32显式cast的FFN/compressor通过普通CLI的FP32 Vector配方运行。自动分段cast交接仍有独立失败。它们不是K分片grid或新版本完整placed-block验收，暂不用于关闭本issue的任何未验证范围。
