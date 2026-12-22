from pathlib import Path
import json,re,ast,statistics as stats,math,zipfile
o=Path('artifacts/eval26')
rows=[json.loads(l) for f in sorted(o.glob('*.jsonl')) for l in f.read_text().splitlines()]
key=lambda x:(x['op'],*x['shape'],x['policy'])
a={key(x):x for x in rows if not x.get('rep')}
rep=[x for x in rows if x.get('rep')]
def val(r):
 if not r:return '—'
 if 'ns' in r:return str(r['ns'])+('' if r['complete'] else '*')
 e=str(r['error'])
 return '容量' if 'capacity' in e else '域外' if 'domain excludes' in e else '异常' if 'quarantined' in e else '拒绝'
def table(t):
 s=t.split('/')
 return '|'+s[0]+'|\n|'+'---|'*(s[0].count('|')+1)+'|\n'+''.join('|'+r+'|\n' for r in s[1:])
ops=['mm','bmm','add','mul','relu','cast','reduce','norm','softmax','transpose','reshape','slice','fuse']
pol=['C','R','M','N','MN','K']
def mat(op,m,k,n):return '|'.join(val(a.get((op,m,k,n,p))) for p in pol)
head='|Core0|复制|M16|N16|MN|K'
cap='算子'+head+''.join('/'+op+'|'+mat(op,512,128,128) for op in ops)
sh='M × K × N'+head+''.join('/'+f'{m} × {k} × {n}|'+mat('mm',m,k,n) for m,k,n in sorted({r['shape'][0:3] if False else tuple(r['shape']) for r in a.values() if r['op']=='mm'}))
gem='M|XPU MN · K · R|gem5 MN · K · R|ρ|Regret'
reg=[]
for m,g in re.findall(r'^(\d+) (\{.*\})$',(o/'strict.log').read_text(),re.M):
 y=list(ast.literal_eval(g).values())
 x=[a['mm',int(m),128,128,p]['ns'] for p in ('MN','K','R')]
 r=y[x.index(min(x))]/min(y)-1
 reg.append(r)
 rho=1-sum((sorted(x).index(u)-sorted(y).index(v))**2 for u,v in zip(x,y))/4
 gem+=f"/{m}|{' · '.join(map(str,x))}|{' · '.join(map(str,y))}|{rho}|{r:.1%}"
assert len(reg)==4
perf='开关|两轮墙钟 s|完整查询|转换查询|完整均值及 P95 ms|转换均值及 P95 ms'
runs=list(map(json.loads,(o/'perf.txt').read_text().splitlines()))
for mode in ['off','on']:
 rs=[(t,l) for i,t,l in runs if i==mode]
 times=[[v for _,l in rs for n,v in l if n==typ] for typ in ['evaluate_fixed_inputs','estimate_transition']]
 perf+='/'+mode+'|'+' · '.join(f'{t:.1f}' for t,l in rs)+'|'+'|'.join(str(len(x)//2) for x in times)+'|'+'|'.join(f'{stats.mean(x):.2f} · {sorted(x)[math.ceil(.95*len(x))-1]:.2f}' if x else '—' for x in times)
same=sum((r.get('ns'),r.get('error'),r.get('method'))==(a[key(r)].get('ns'),a[key(r)].get('error'),a[key(r)].get('method')) for r in rep)
print(gem,perf,len(a),len(rep),same)
doc=Path('docs/xpu_eval26.md')
doc.write_text(f"""# A4E · ArchLab 2.7.2 后端评估

### 1　gem5 实测排名

固定 K=N=128，BF16，4×4 阵列。MN 对应 gemm_local，输入按行、列分片。K 对应 gemm_internal_xw，两个输入均二维分片。R 对应 gemm_replicated_output，输入输出完全复制。三者分别按输入放置契约对齐。R 的输出契约与另两者不同，单独比较同输出 MN 和 K 仍有相同的 Top-1 结果。

{table(gem)}
四个形状中命中 {reg.count(0)}/4，平均 Regret {stats.mean(reg):.1%}。Regret 按 XPU 选中布局在 gem5 的周期除以该行最低周期再减一。128、256 行的排序反转都发生在计时不完整的 K 与完整的 MN 之间。两端内部转换、TileLang ZZ 与 XPU row_major 及指令选择未对齐。这里只度量按输入放置选路径的风险，不将模拟 ns 与 gem5 cycles 强行换算。不能由这三种布局推断所有布局的最佳方案。

[严格复测](../artifacts/eval26/strict.log)使用随机种子 42 和 BF16 参考输出，rtol 0.03、atol 0.002，四组各三条路径通过，周期与初次测试一致。[初测](../artifacts/eval26/gem5.log) M=32 遇设备参数映射错误，未参与统计。[三段链](../artifacts/eval26/chain.log) GEMM → SiLU → ReLU 有 13/16384 个元素超差，存在极大异常值，不能引用全链周期。当前未取得独立跨核转换、Core0、单轴 16 分片和 10/11 段 FFN 的等价 gem5 数据，也没有完成绝对误差校准。

### 2　接口能力矩阵

{len(a)} 个不同请求，另有 {len(rep)} 个重复请求，其中 {same} 个返回相同的时延、方法名与错误信息。数字为向上取整的 ns，星号为估算。域外表示未进入后端，异常为适配器隔离的后端错误，拒绝包括无法判定可行性的请求。— 表示未测试。固定 M=512，K=N=128，BMM 批次 2。非矩阵算子的 M、N 指输入前后两个维度。fuse 为矩阵乘加 ReLU，norm 为 RMS 归一化，reduce 为末轴均值。每个请求为独立单段预放置。

{table(cap)}
BMM 在 Core0 触发容量预检，分布式路径报告 unsupported Dense contract。切片、转置和归约等不符合普通同形 MAP 限制。域外例子包括当前适配器无法精确编码的 mesh_as_line，具体见[全核审计](allcores.md)。

### 3　尺寸、容量与一致性

{table(sh)}
M=127/129 时 K 路径不可用，128 时可用。Core0 在 1024 行触发容量检查。512³ 时只剩 MN 和 K 返回成本。不同形状成功集合变化会影响排名。候选计时优先级与同实现交叉验证见[MLA 专题](archlab_mla_timing_zh.md)。

### 4　查询开销

{table(perf)}
MLA 固定 Matmul 后切开，预放置、无 Beam，顺序 off/on/on/off。每轮重新建会话，计入命令入口到写出结果的时间，未计 Python 进程启动。两项剪枝同时开关，最终均为 387 ns。仅两轮，无法分离进程内缓存和机器负载。百分位为合并样本的最近秩。

### 5　跨段与复现

[拆分 FFN 及转换矩阵](split10.md)覆盖四个尺寸、共享输入、跨段布局选择及 100 组供数请求。512 行 Beam 1 为 4095 ns，无 Beam 为 2523 ns。转换下界只用于剪枝。尚未独立证明所有历史状态可合并，或副本生命周期和重复计费均正确。

在项目根目录执行 bash artifacts/eval26/run.sh 和 PYTHONPATH=src OMP_NUM_THREADS=1 .venv-pt2/bin/python scripts/eval26_perf.py。gem5 使用开发容器 tilelang-samples 的 samples/placement_optimizer_blocks 测试环境，复测代码见 [strict.py](../artifacts/eval26/strict.py)，需位于该包内作为 pytest 模块运行。重新汇总用 scripts/report_eval26.py。
""")
p=Path('docs/placement.html')
s=p.read_text()
i=s.index("page('后端验证") if "page('后端验证" in s else s.index("page('03　排名变化")
j=s.index("page('03　排名变化")
slides="""page('后端验证　 /　 gem5','四个尺寸中，XPU 两次选中周期最低的布局',table('"""+gem+"""','dense')+'<p>每格顺序相同，依次为 M/N 二维分片、K 分片、全复制。K=N=128。XPU 用 ns，gem5 用 cycles，ρ 为行内 Spearman 相关系数。</p><aside>只比较三种输入布局。128 和 256 行时 XPU 选 K，gem5 的 MN 更快。四组平均额外周期为 14.8%。架构实现和内部布局仍有差异。</aside>','来源　eval26/strict.log · 四组 BF16 数值复测通过')
page('后端验证　 /　 证据边界','单算子通过，三段链未通过数值检查','<article><div><strong>12 条</strong>单次 Matmul 路径通过数值复测，rtol 0.03，atol 0.002。</div><div><strong>13 个</strong>GEMM → SiLU → ReLU 输出元素超差，排除整链性能比较。</div></article><aside>32 行编译失败。10 段和 11 段 FFN 仍为 XPU 模拟结果。两端计时窗口未校准，暂不报告绝对时延误差。</aside>','来源　eval26/chain.log · gem5.log')
page('后端验证　 /　 搜索时间','完整查询减少 41%，墙钟降幅约 6%',table('"""+perf+"""','dense')+'<p>同一进程按关、开、开、关运行。MLA 固定两段，四次总模拟成本均为 387 ns。</p><aside>查询成本与请求内容有关。转换预选可能过滤大量廉价查询。只有两次重复，不能据此推广平均加速。</aside>','来源　eval26/perf.txt · 完整和转换查询次数均按单轮统计')
"""
p.write_text(s[:i]+slides.replace('14.8%',f'{stats.mean(reg):.1%}')+s[j:])
with zipfile.ZipFile('placement_split10.zip') as z,zipfile.ZipFile('xpu_eval26.zip','w',zipfile.ZIP_DEFLATED) as out:
 for n in z.namelist():
  if n!=str(p):out.writestr(n,z.read(n))
 for n in [p,doc,*Path('scripts').glob('*eval26*.py'),*o.glob('*')]:out.write(n)
