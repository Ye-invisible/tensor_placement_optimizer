"""Build the 12-slide offline handover and verify the reported runs."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv)>1 else "artifacts/final")
def read(p):
    return json.loads(Path(p).read_text())
rows = read("evidence/dag_oracle.json")
assert len(rows)==160
assert all(x["oracle"]==x["exact"]==x["pruned"] for x in rows)
hits=[sum(x[k]==x["oracle"] for x in rows) for k in ("mapping","beam1","beam4")]
assert hits==[146,98,158]
tab="行数 M|固定 M|固定 N|Beam 1|Beam 4|Exact|计时完整段"
summary=[]
for m in (32,128,512,1024):
    baseline=read(f"artifacts/split10/m{m}.fixed.json")
    fixed=[baseline[k]['ns'] for k in ['00','11']]
    totals=[]
    for b in ('1','4','exact'):
        r=read(root/f'm{m}_{b}.json')
        assert r['mapping_baseline_pruning'] is False and r['transition_preselection']
        assert r['search_mode']==('exact' if b=='exact' else 'beam')
        assert r['beam_width']==(None if b=='exact' else int(b))
        assert r['initial_input_policy']=='preplaced' and r['output_policy']=='retain'
        assert r['segmentation']=='kernel' and r['placement_set']=='full'
        steps=r['decisions']
        assert len(steps)==10 and sum(x['latency_ns'] for x in steps)==r['total_latency_ns']
        totals.append(r['total_latency_ns'])
    assert totals[2]<=min(totals[:2]+fixed)
    full=sum(x['metrics']['xpu_metrics']['compute_timing_complete'] for x in steps)
    old=read(f'artifacts/split10/m{m}_bexact.json')['total_latency_ns']
    summary.append(dict(M=m,fixed_M=fixed[0],fixed_N=fixed[1],beam1=totals[0],beam4=totals[1],
                        exact=totals[2],previous_heuristic=old,complete=full,queries=r['stats']['cost_queries']))
    tab+='/'+ '|'.join(map(str,[m,*fixed,*totals]))+f'|{full} ÷ 10'
    if m==512:
        reduction=f'{1-totals[-1]/totals[0]:.1%}'
        case='执行段|Beam 1|Beam 4|Exact'
        for name,indices in [('两个投影',[0,2]),('两次分支汇合',[5,8]),('其余逐点计算',[1,3,4,6,7]),('最终投影',[9]),('合计',range(10))]:
            case+='/'+name
            for b in ('1','4','exact'):
                ds=read(root/f'm512_{b}.json')['decisions']
                case+='|'+str(sum(ds[i]['latency_ns'] for i in indices))
print(summary)
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
template=Path('docs/placement.html').read_text()
part=template[:template.index("page('A4E 放置实验")]
part=part.replace('A4E 张量放置优化 · 实验汇报','张量放置优化 · 结题汇报')
slides="""
page('项目结题　·　2026.12.18','跨 Kernel 张量放置优化','<p>固定执行顺序，在计算、转换和张量复用之间选择总代价最低的可行路径。</p><br><p><b>160 组</b>　穷举验证　　 <b>4 种规模</b>　FFN 复测　　 <b>3 类限制</b>　后端评估</p>','方向键翻页　·　M 目录　·　F 全屏　·　Ctrl + P 打印',true)
page('01　问题','同样的计算图，数据放在哪里更便宜？','<p>模型输入为已切分的 PT2 子图。每段从当前张量位置取数，执行后产生自然输出，留给后续消费者使用。</p><article><div><b>全局 DRAM</b><br>初始输入可以驻留在全局内存。</div><div><b>Core0 RSRAM</b><br>完整张量放在单核本地存储。</div><div><b>全核 RSRAM</b><br>在 4 × 4 阵列上复制或按行、列分片。</div></article><aside>约束包括容量、输入布局兼容性和后端可行性。给定切分与拓扑序，目标是最小化所有段的模拟成本之和。</aside>','设计范围　单卡 A4E · 固定执行顺序 · 物理放置')
page('02　算法','用活跃张量的物理状态做动态规划','<p><b>Dᵢ₊₁(S′) = min [ Dᵢ(S) + ⌈ Lᵢ(S, 请求) ⌉ ]</b></p>'+table('步骤|决策/保留|存储未来仍需使用的张量位置及后端物理凭据/扩展|枚举当前段请求，后端返回含供数的时延和输出/合并|后继状态完全等价时，只保留累计成本最低的路径/回溯|从最低成本的可行终态恢复逐段放置')+'<aside>最优性依赖状态足以决定后续成本与可行性、下界有效、候选枚举完整。范围限于本次后端返回的候选。</aside>','源码　physical_dp.py · backends/xpu/placed_block.py')
page('03　分支与复用','共享前驱只计一次，两条分支都计费','<p>A 产生 a，B 和 C 都消费 a，D 汇合两路结果。下表按固定顺序串行执行。</p>'+table('段|耗时 ns|执行后仍需保留|累计 ns/A|10|a|10/B|20|a、b|30/C|30|b、c|60/D|5|图输出|65')+'<aside>当 a 还直接供给 D 时，执行完 C 仍须保留 a，并计入容量。只有候选方案之间才取最小值。</aside>','验证　tests/test_dag_oracle.py · 菱形与跨层复用')
page('04　独立验证','精确搜索和界限剪枝均命中 160 组穷举最优值',table('图形|原始 DP|界限剪枝|映射基线|Beam 1|Beam 4/串行|40|40|38|30|40/分支汇合|40|40|35|25|40/跨层复用|40|40|40|22|38/多分支|40|40|33|21|40/共 160 组|160|160|146|98|158')+'<aside>每图 20 套成本 × 2 种容量。映射基线在 14 组中误剪，已改为显式启用。反例中局部少花 1 ns，却使总成本从 50 增至 59 ns。</aside>','人工模型　单副本、段后容量、3 种布局 · evidence/dag_oracle.json')
page('05　规模复测','10 段 FFN 的四组搜索对照',table('@TABLE@','dense')+'<p>BF16，输入 M × 128。Gate 和 Up 分开投影。固定 M 切行，固定 N 切特征。固定策略沿用原始回放，三列搜索均关闭映射基线。</p><aside>计时完整列仅统计 Exact 路径。Beam 1 只为 Exact 提供可行上界，第二遍不限制状态数量。所有数值均为模拟 ns。</aside>','复测　artifacts/final · preplaced + retain · full 域')
page('06　案例','512 行时，全局搜索比 Beam 1 少花 @GAIN@',table('@CASE@')+'<aside>Beam 1 让两个分支分别切行和切特征。Beam 4 协调两路布局，汇合时节省 1497 ns。只看单个投影，无法看出后续供数成本。</aside>','范围　输入免费预放置，含跨段转换，未计统一回写 · 模拟 ns')
page('07　观察','为何原七组中 74 个输出留在 Core0？','<figure><span style="width:100%"><i style="width:88.1%">Core0　74</i><i style="width:10.7%">9</i><i style="width:1.2%;background:#a8bbb9"></i></span></figure><p>共 84 个边界输出，另有 9 个在全核，1 个在全局 DRAM。边界位置不能直接推断计算核数。</p>'+table('MiniMax FFN · Beam 4|Core0 输出|全核输出/含 getitem，32 行|9|2/含 getitem，512 行|3|8/拆分投影，512 行|0|10')+'<small>原七组包含两个 BF16 变体和一组透传适配。图改写还改变了投影形状。</small>','历史观察　kernel7 · ffn11 · split10')
page('08　接口边界','数据可以分片，算子还需要合法的执行映射',table('512 行独立段|全核可行组合|主要约束/Matmul|10 ÷ 81|K 分片及网格轴兼容性/getitem|0 ÷ 9|只接受普通同形 MAP/clamp|9 ÷ 9|单输入逐点映射可行/mul|9 ÷ 81|两个局部操作数必须兼容')+'<aside>全核请求含完整复制。全复制也能看到 16 个计算簇活动，因此活跃核数无法直接换算为并行收益。</aside>','接口测试　ffn11/allcores.jsonl · 两次矩阵乘和三个逐点或取片段，共 261 个请求')
page('09　gem5 对照','四个尺寸中，两次选中 gem5 周期最低的布局',table('M|XPU 推荐|gem5 最低|推荐周期|最低周期|额外周期/128|K|MN|7819|6406|22.1%/256|K|MN|9308|6781|37.3%/512|MN|MN|7454|7454|0%/1024|MN|MN|8730|8730|0%')+'<p>K=N=128。每行比较 K 分片、MN 二维分片与全复制，12 条单算子路径均通过数值检查。</p><aside>两次排名反转均涉及估算计时。两端布局与实现仍有差异，仅比较排名。三段链数值未通过，不纳入性能结论。</aside>','归档　eval26/strict.log · chain.log · 未验证整图硬件加速比')
page('10　切分敏感性','MLA 选中不同实现，表面时延相差约五倍',table('Core0 实现|独立 Matmul|融合三个 getitem|增量 ns/SLOTTED|276.5625|314.0625|37.5/ODMA|1582.8125|1620.3125|37.5')+'<article><div><b>独立段</b><br>11 个候选中优先返回计时完整的 ODMA。</div><div><b>融合段</b><br>只生成默认 SLOTTED，时延含估算。</div></article><aside>同一矩阵实现下增量一致。跨实现比较混入权重重排计费差异，不能将差额归因于融合。</aside>','证据　evidence/mla_timing · 原始模拟 ns')
page('11　结题与交接','交付范围与后续依赖','<p><b>已交付</b>　固定拓扑序 DP、生命周期管理、可选启发式、独立穷举测试、FFN 复测与原始记录。</p><p><b>结论边界</b>　算法在所测人工模型上与穷举一致。真实图的收益以当前 XPU 返回的成本为准。</p><p><b>后端待跟进</b>　分布式算子映射、融合候选覆盖、计时校准和 gem5 多段数值异常。</p><aside>交接入口　HANDOVER.md　　核心数据　artifacts/final/summary.json</aside>','交付　代码 · 测试 · 复现实验 · 后端问题证据')
"""
assert slides.count("page('")==12
Path('docs/final.html').write_text(part+slides.replace('@GAIN@',reduction).replace('@TABLE@',tab).replace('@CASE@',case)+template[template.index("const slides="):])
