# A4E 全核表达能力审计

范围为 ArchLab 2.7.2 的 placed-block 公开接口及本仓库适配层。输入取 MiniMax FFN M=512，独立预放置，不包含跨段供数。这里只评估模拟器，未验证硬件。

## 物理布局、算子映射和执行证据

- archlab/application/placed_block_contracts.py 第 96 行定义 PhysicalPlacement，owner 可取 global、core0、all_cores。公开值必须 complete。placed_block_placement.py 第 26–47 行要求匹配最大执行组，不能用 mesh_shape 选择任意子集。
- [适配层](../src/tensor_placement_optimizer/backends/xpu/placed_block.py#L676) 对 all_cores 传入 4×4，独立绑定 row 和 col。两者可绑定同一个张量轴，后端按 row 再 col 递归分片。以长度 256 为例，每核 16 个元素。显式 mesh_as_line 在编码前过滤，不能保证不均匀尺寸下与递归分片逐核等价。
- placed_block_localization.py 第 29、150 行约束单个 contraction 和 K 分片几何。placed_block_pointwise.py 第 32 行要求普通同形 MAP。接口描述了数据后，后端还需要能生成该算子的局部执行方案。
- 每个输入有 9 种选择。表中 R 为复制，两个字符依次表示 row、col 绑定。Matmul 的左矩阵轴为 M、K，右矩阵轴为 K、N。计费取每组返回结果中最低 ns，活动核按 resource_occupancy 中 tensor 或 vector 忙时大于零的 cluster 去重。不能由此判断同时执行、无重复或实际利用率。

## 第一段 Matmul 的完整组合矩阵

行是左输入，列是权重。× 表示未返回可行结果，星号表示计时不完整。

|A / B|RR|RK|RN|KR|KK|KN|NR|NK|NN|
|---|---|---|---|---|---|---|---|---|---|
|RR|5771|×|1646|×|×|×|1646|×|644*|
|RM|4421|×|×|×|×|×|1196|×|×|
|RK|×|×|×|×|×|×|×|×|×|
|MR|4421|×|1196|×|×|×|×|×|×|
|MM|4083|×|×|×|×|×|×|×|×|
|MK|×|×|×|×|×|1455*|×|×|×|
|KR|×|×|×|×|×|×|×|×|×|
|KM|×|×|×|×|×|×|×|×|×|
|KK|×|×|×|×|×|×|×|×|×|

## 逐算子拒绝原因

### kernel_0　10/81 可行

- 64 次　K-sharded placement requires compatible M/K and K/N member regions
- 7 次　one mesh dimension cannot shard both matrix output axes

### kernel_1　0/9 可行

- 9 次　getitem/materialize: placed pointwise requires an ordinary same-shape MAP

### kernel_3　9/9 可行


### kernel_6　9/81 可行

- 66 次　pointwise target requires equal compact member-local operands
- 6 次　pointwise operands require matching requested regions

### kernel_10　10/81 可行

- 64 次　K-sharded placement requires compatible M/K and K/N member regions
- 7 次　one mesh dimension cannot shard both matrix output axes

[261 条原始结果](../artifacts/ffn11/allcores.jsonl) · [探测脚本](../scripts/probe_ffn_allcores.py)

在项目根目录运行

    PYTHONPATH=src .venv-pt2/bin/python scripts/probe_ffn_allcores.py ~/archlab-2.7.2-source/xpu-simulator-v2.7.2
