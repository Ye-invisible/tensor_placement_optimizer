"""Render the audit JSONL files as Markdown."""
from pathlib import Path
import json

print("""# ArchLab A4E 输入放置审计

自动切分用 segment，逐算子用 kernel。每格为可行组合数/后端域过滤后组合数及最低模拟 ns。透传张量固定在 core0，各段独立免费预放置，未计段间转换，不可累加预测全图耗时。全核分片要求全部输入在全核 RSRAM 且至少一个输入分片。混合存储和含 DRAM 的组合另见原始数据。BF16 变体单列。
""")
for path in sorted(Path('artifacts/block_audit').glob('*.jsonl')):
    print(f'\n## [{path.stem}](../{path})\n')
    print('|段|输出|core0|全核分片|全核纯复制|分片拒绝原因及次数|')
    print('|---|---|---|---|---|---|')
    for r in map(json.loads, path.read_text().splitlines()):
        if 'mode' in r:
            continue
        g = r['groups']
        for v in g.values():
            assert v['ok'] + sum(v['reasons'].values()) == v['total']
        cells = [r['block'], ', '.join(r['outputs'])]
        for key in ['C', 'A', 'A_replica']:
            v = g[key]
            cells.append(f"{v['ok']}/{v['total']} · {v['ns'] if v['ok'] else '—'}")
        cells.append('<br>'.join(f'{m} ×{n}' for m,n in g['A']['reasons'].items()).replace('|','/'))
        print('|'+'|'.join(cells)+'|')
