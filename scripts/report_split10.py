from pathlib import Path
import json,zipfile
o=Path('artifacts/split10')
tab='M|Core0|固定 M|固定 N|Beam 1|Beam 4|无 Beam'
details=''
for m in [32,128,512,1024]:
 f=json.loads((o/f'm{m}.fixed.json').read_text())
 vals=[str(f[k].get('ns','容量不足')) for k in ['core0','00','11']]
 details+=f'\n### M = {m}\n\n'
 for b in ['1','4','exact']:
  p=o/f'm{m}_b{b}.json'
  if not p.exists():
   vals.append('待测')
   continue
  d=json.loads(p.read_text())
  r=d['decisions']
  assert len(r)==10 and sum(x['latency_ns'] for x in r)==d['total_latency_ns']
  vals.append(str(d['total_latency_ns']))
  details+=f"- [{b}](../{p}) 完整查询 {d['stats']['cost_queries']} 次，计时完整 {sum(x['metrics']['xpu_metrics']['compute_timing_complete'] for x in r)}/10，逐段 ns "+' → '.join(str(x['latency_ns']) for x in r)+'\n'
 tab+='/'+str(m)+'|'+'|'.join(vals)
 keys=['global','core0','00','11','01']
 details+='\nClamp 供数对照，行是来源，列是请求，单位 ns。每格为转换下界 / 整段成本。— 表示未返回对应值。\n\n|来源|DRAM|Core0|M|N|MN|\n|---|---|---|---|---|---|\n'
 for a,name in zip(keys,['DRAM','Core0','M','N','MN']):
  details+='|'+name+'|'
  for z in keys:
   v=f['transition'][a+'-'+z]
   details+=' / '.join(str(v[k]) if v[k]!=None else '—' for k in ['lower_bound_ns','segment_ns'])+'|'
  details+='\n'
print(tab)
report=Path('docs/split10.md')
report.write_text("""# 拆分投影后的 MiniMax FFN 实验

原投影权重按列分成 Gate 和 Up，删除 chunk 及两个 getitem。保留 BF16 和原有门控公式，不额外增加残差。四种 M 的导出样本与随机样本均与原图同尺寸 PyTorch 输出逐元素一致。未验证硬件数值。ArchLab A4E，首次使用预放置，保留输出。逐段取整后累加，单位 ns。

|"""+tab.replace('/','|\n|').replace('M|Core0|固定 M|固定 N|Beam 1|Beam 4|无 Beam|','M|Core0|固定 M|固定 N|Beam 1|Beam 4|无 Beam|\n|---|---|---|---|---|---|---|')+"""|

固定策略逐段请求输入并接受自然输出。固定 M 切行、权重复制。固定 N 切特征，Matmul 左输入复制、右输入切列。两者使用 4×4 两轴递归切分。全 DRAM 请求在第二段被拒绝，后端不支持在线转回 DRAM。1024 行固定 Core0 最少需要 1081344 B，超过 1048576 B。无 Beam 使用 Beam 1 提供初始上界，搜索范围仍受接口约束。

512 行无 Beam 选择二维分片，前两个投影各多花 64 ns，末段从 1060 降至 807 ns，净省 125 ns。相比 Beam 1，Beam 4 第二次投影比 Beam 1 多 50 ns，两次乘法分别节省 900、597 ns。对固定 N 的优势全部在末段，3272 降为 1060 ns。两个 Beam 的 10 段均有计时缺口，不能据此推断实机收益。转换矩阵在第二段 clamp 上独立更换来源和请求，包含执行及供数。下界与段成本不可相加。

复现入口为 [导出及 Beam](../artifacts/split10/run.sh)、[固定策略](../artifacts/split10/fixed.sh)、[无 Beam](../artifacts/split10/exact.sh)。在项目根目录依次执行后运行 python3 scripts/report_split10.py。
"""+details)
p=Path('docs/placement.html')
s=p.read_text()
start=s.index("page('实验对照") if "page('实验对照" in s else s.index("page('03　排名变化")
end=s.index("page('03　排名变化")
s=s[:start]+"""page('实验对照　 /　 拆分 Gate 和 Up','去掉 getitem 后，10 段都能输出到全核',table('"""+tab+"""')+'<p>分别计算两次投影，保留原始权重与门控公式。四种尺寸各测两个输入，PyTorch 输出与原图逐元素一致。Beam 4 在四组均取得全核输出。</p><aside>表内为模拟 ns。固定 M 切行，固定 N 切特征。全 DRAM 在第二段请求回写时被拒绝。1024 行 Core0 需要 1056 KiB，超过 1024 KiB。</aside>','来源　split10 · 逐 Kernel · preplaced · retain')
page('实验对照　 /　 512 行','第二个投影多花 50 ns，两个乘法省下 1497 ns',table('执行段|Beam 1|Beam 4|变化 ns/Up 投影|544|594|+50/第一次双输入乘法|975|75|−900/第二次双输入乘法|672|75|−597/其余七段|1904|1904|0/合计|4095|2648|−1447')+'<aside>Beam 1 的两条分支分别切特征和行。Beam 4 让两条分支都切特征，合并成本随之降低。两条路径的 10 段均有计时缺口。</aside>','来源　m512_b1 · m512_b4　｜　段成本包含转换')
page('实验对照　 /　 供数成本','同一个 Clamp，改变输入来源会增加多少成本？',table('来源 → 请求|转换下界|整段 ns|相对同布局供数/M → M|0|50|0/N → M|11|1077|+1027/Core0 → M|187|2307|+2257/M → Core0|187|2741|+1941/Core0 → Core0|0|800|0')+'<aside>固定 512 × 128 输入。增量按同一目标布局减去无需转换时的段成本。下界仅供剪枝使用，不能作为真实搬运时间。</aside>','来源　m512.fixed.json · 其余尺寸与 5 × 5 矩阵见 split10.md')
"""+s[end:]
p.write_text(s)
with zipfile.ZipFile('placement_allcores.zip') as z,zipfile.ZipFile('placement_split10.zip','w',zipfile.ZIP_DEFLATED) as w:
 for n in z.namelist():
  if n!=str(p):w.writestr(n,z.read(n))
 for n in [p,report,'scripts/split_fixed.py','scripts/report_split10.py','examples/export_real_blocks_pt2.py',*o.glob('*')]:w.write(n)
