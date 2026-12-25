import json
from pathlib import Path
root = Path(__file__).resolve().parents[1] / "artifacts/heads_one512"
history = json.loads((root / "branch_open.json").read_text())["history"]
for r in history:
    if r["error"] or len(r["steps"]) != 18:
        continue
    steps = r["steps"]
    plan = r["plan"]
    print('qa kv kpe output', *(plan[k] for k in ('qa','kv','kpe','output')),
          'first4 last5 total', *(sum(s['ns'] for s in seq)
          for seq in (steps[:4], steps[-5:], steps)))
