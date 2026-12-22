"""Compare DP to the best feasible uniform placement in each oracle case."""
import runpy
from pathlib import Path

oracle = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_dag_oracle.py"))
rows = list(oracle["cases"]())
fixed = []
for row in rows:
    deps = oracle["GRAPHS"][row["graph"]]
    nodes = "ABCDE"[:len(deps)]
    peak = max(len(set(nodes[:i]) & set("".join(deps[i:]) + nodes[-1]))
               for i in range(1, len(nodes)+1))
    # All internal edges stay local. Only edges from external X can move.
    fixed.append(min(sum(cost[p] for cost in row["costs"].values())
                     + "".join(deps).count("X") * oracle["MOVE"][0][p]
                     for p in range(3) if p or peak <= row["cap"]))
print("best uniform total", sum(fixed))
for mode in ("exact", "pruned", "mapping"):
    values = [r[mode] for r in rows]
    print(mode, "optimal", sum(v == r["oracle"] for v,r in zip(values,rows)),
          "total", sum(values), "queries", sum(r[mode+"_queries"] for r in rows),
          "wins/ties/losses", [sum((v > f)-(v < f) == i for v,f in zip(values,fixed))
                               for i in (-1,0,1)])
