# 固定拓扑序 DP 的独立穷举验证

[测试代码](../tests/test_dag_oracle.py) · [逐例结果、代价与路径](../evidence/dag_oracle.json)

采用串行调度，所有节点执行一次，每条依赖边独立计转换。额外的菱形算例固定 A、B、C、D 分别耗时 10、20、30、5 ns，DP 返回 65 ns。共享生产者 A 只计算一次。

## 最优值命中数

|图|穷举对照数|原始 DP|上界与转换下界|映射基线|Beam 1|Beam 4|
|---|---:|---:|---:|---:|---:|---:|
|A→B→C|40|40|40|38|30|40|
|A→B、C 汇合到 D|40|40|40|35|25|40|
|A→B→C→D 且 A→D|40|40|40|40|22|38|
|A→B、C，B→D，C、D→E|40|40|40|33|21|40|
|合计|160|160|160|146|98|158|

每图 20 套确定性随机计算成本（种子 0–19，1–50 ns），分别限制段后存活的 Core0 张量数为 1 或 3。输入 X 初始位于 C。单节点请求所有输入与输出同位置，C、M、N 分别代表 Core0、行分片、列分片。C 和 M/N 互转 10 ns，M 与 N 互转 20 ns。保留原始输入，转换结果仅本次消费。穷举直接遍历每节点的三种选择，按跨切点的依赖计算存活集合。逐段核对 DP 返回路径的源位置、请求、生命周期、容量和计费。界限剪枝使用首个可行计划成本为上界，转换成本本身为下界。映射基线单独开启转换预选和 mapping_baseline_pruning，不加外部上界。

## 反例与结论

三段链 A、B、C 的三列计算成本按 C、M、N 排列，分别为 (30,40,24)、(18,9,12)、(44,1,22)。输入从 Core0 出发。B 采用 M 的局部成本为 10+9=19，大于留在 Core0 的 18。[映射基线判断](../src/tensor_placement_optimizer/physical_dp.py#L297) 会舍弃这条路径。最后一段需要 M，提前转换的 CMM 总计 30+19+1=50，延后转换的 CCM 总计 30+18+11=59。两者后继状态不同，局部成本无法证明全局支配。

结题时将开启该启发式的历史结果标为无 Beam 搜索。若要求精确对照，应关闭映射基线且不设 Beam 宽度，CLI 显式传入 --no-mapping-baseline-pruning --incumbent-beam-width 0。本次没有证明历史 XPU 案例一定发生误剪。覆盖范围限于单副本、固定拓扑序和段后容量，未验证多副本、段内临时峰值及硬件时延。

## 复现

在项目根目录执行

    PYTHONPATH=src .venv-pt2/bin/python -m unittest discover -s tests -p 'test_dag_oracle.py'
    PYTHONPATH=src .venv-pt2/bin/python tests/test_dag_oracle.py > evidence/dag_oracle.json
