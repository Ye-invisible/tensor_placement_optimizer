# A4E 张量放置优化交接

优先阅读 [12 页结题汇报](docs/final.html) 和 [四组复测](artifacts/final/summary.json)。HTML 离线打开，方向键切页，M 打开目录，F 全屏。详细历史研究保留在 [附录](docs/placement.html)。历史文件名中 bexact 表示当时未限 Beam 宽度，但启用了映射基线，结题以 artifacts/final 为准。

## 已交付范围

- [DP 实现](src/tensor_placement_optimizer/physical_dp.py) 按固定拓扑序串行累计，保留活跃张量、位置及后端凭据。来源转换计入段成本。状态等价才合并。
- [后端接入](src/tensor_placement_optimizer/backends/xpu/placed_block.py) 负责边界请求、自然输出和转换下界。多个实现可能在上层 DP 之前被筛除。
- [独立穷举](docs/dag_oracle_zh.md) 对照覆盖单副本、段后容量、分支汇合和跨层复用。160 组中完整 DP 和有效成本界限均与穷举一致。映射基线有 14 组次优，默认关闭。CLI 显式开启 --mapping-baseline-pruning 时，无 Beam 结果标记 heuristic。--beam-width 始终为近似模式。
- 复测使用原始 split10 输入，full、逐 Kernel、preplaced、retain。转换预选开启，映射基线关闭。Exact 首轮 Beam 1 只提供可行上界，第二遍不限制状态宽度。结论限于固定切分、充分的状态签名、有效下界和后端返回的候选集合。未联合优化执行顺序、并发和任意多副本。

## 复现

从项目根目录运行。实测 Python 3.12.7、PyYAML 6.0.4、PyTorch 2.14.1+cpu、ArchLab 2.7.2 A4E。压缩包不含虚拟环境、第三方模拟器、gem5 容器。独立穷举只需 Python 3.11 以上和 PyYAML。完整测试还需原工程 third_party/xpu-simulator。

```bash
export PYTHONPATH=src
python3 -m unittest discover -s tests -p test_dag_oracle.py
# 原开发环境全量回归
.venv-pt2/bin/python -m unittest discover -s tests
# 从已归档的 12 份 JSON 重新核对并生成汇报，无需运行后端
python3 scripts/final_report.py
```

以下命令重新执行四种尺寸的 Beam 1、Beam 4 和 Exact 搜索。默认脚本并行启动 12 个进程，建议在原开发机运行。OUT 用于分离新旧数据。报告生成会刷新 docs/final.html。

```bash
export PYTHON=.venv-pt2/bin/python
export ARCHLAB_ROOT="$HOME/archlab-2.7.2-source/xpu-simulator-v2.7.2"
export OUT=artifacts/recheck
bash artifacts/final/run.sh
python3 scripts/final_report.py "$OUT"
```

单例命令如下。更换 m512 为 m32、m128、m1024 即可切换行数。

```bash
PYTHONPATH=src .venv-pt2/bin/python -m tensor_placement_optimizer.cli \
  artifacts/split10/m512.yaml --archlab-root "$HOME/archlab-2.7.2-source/xpu-simulator-v2.7.2" \
  --kernel-cuts --placement-set full --initial-input-policy preplaced --output-policy retain \
  --transition-preselection --no-mapping-baseline-pruning --incumbent-beam-width 1 \
  --output /tmp/placement-m512.json
```

## 证据和交接边界

| 材料 | 说明 |
|---|---|
| [测试记录](artifacts/final/tests.txt) | 原工作区全量测试 |
| [逐例穷举](evidence/dag_oracle.json) | 最优值、路径和查询数 |
| [固定策略及供数](docs/split10.md) | 固定 M、固定 N 及 Clamp 转换矩阵。无 Beam 列为历史配置 |
| [全核矩阵](docs/allcores.md) | XPU 接口表达与执行映射的区别 |
| [gem5 复核](docs/xpu_eval26.md) | 12 条单算子数值通过，4 个尺寸中 2 次排名反转 |
| [切分专题](docs/archlab_mla_timing_zh.md) | 同一矩阵实现下，增加三个 getitem 均增加 37.5 ns |

当前可交付优化器与后端评估。真实 FFN 性能仍受估算段影响，gem5 三段链有 13 个元素超差。后端后续可分别跟进分片映射、计时覆盖和多段运行时正确性。未将模拟成本降幅作为硬件加速比。
