# TileLang 到 PT2 实验套件

## 范围

第一阶段把四个真实 TileLang case 转成可复现 PT2 输入。这里的转换是逐 case
审计的语义适配，不是任意 TileLang 程序的自动解析器。

每个 case 同时记录以下身份。

- 原始 TileLang 源文件及 SHA256
- tilelang-samples Git revision
- 负责重建 PyTorch 语义的 adapter
- 固定输入、输出、shape 和 dtype
- PT2 文件及 SHA256
- 后续改写 TileLang 与 gem5 runner 状态

## 运行

    .venv-pt2/bin/python scripts/export_tilelang_pt2_suite.py \
      --samples-root /home/yesimeng/projects/tilelang-samples \
      --output-dir artifacts/tilelang-pt2-suite

输出目录包含四个 PT2 和 tilelang_pt2_suite.json。导出器会对每个 case 比较 eager
PyTorch 与 PT2 reload 输出，任何输出数量或数值漂移都会使导出失败。

当前 case 包括 MiniMax Dense FFN、Residual Add + RMSNorm、MLA Q/KV-A Projection
和 Projection + RMSNorm + Projection。最后一个 case 已有真实 gem5 baseline runner，
结果是 18320 + 14398 + 18320 = 51038 cycles。其余三个 case 的改写 TileLang runner
属于第二阶段。

## 下一阶段接口

第二阶段读取 tilelang_pt2_suite.json 和 optimizer 输出，为每个 logical kernel 生成或
选择 TileLang placement realization。每个 realization 必须沿用 manifest 中相同输入输出
契约，并分别保存以下证据。

1. 改写后的 TileLang 源码
2. placement 与 layout
3. gem5 数值正确性结果
4. 每个 launch 的 cycles
5. 原版与改写版的同口径比较

Mimic 代价、XPU simulated ns 与 gem5 cycles 保持为三个不同证据域。
