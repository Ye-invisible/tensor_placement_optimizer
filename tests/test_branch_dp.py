import unittest
from math import inf
from test_dag_oracle import cases, GRAPHS, MOVE
from tensor_placement_optimizer.branch_dp import eliminate, serial_replay


def solve(row):
    deps = GRAPHS[row['graph']]
    nodes = 'ABCDE'[:len(deps)]
    factors = []
    checks = []
    for i, (n, parents) in enumerate(zip(nodes, deps),1):
        def local(*values, costs=row['costs'][n]):
            return costs[values[-1]] + sum(MOVE[x][values[-1]] for x in values[:-1])
        factors.append((parents+n, local))
        live = set(nodes[:i]) & set(''.join(deps[i:])+nodes[-1])
        if len(live)>row['cap']:
            checks.append((sorted(live), lambda *v: v.count(0)<=row['cap']))
    result = serial_replay(dict(X=[0], **{n:range(3) for n in nodes}), factors, checks)
    p = result['plan']
    assert all(f(*(p[n] for n in scope)) for scope,f in checks)
    replay = [f(*(p[n] for n in scope)) for scope,f in factors]
    return result['cost'], sum(replay)


class BranchTests(unittest.TestCase):
    def test_against_exhaustive(self):
        for row in cases():
            self.assertEqual(solve(row), (row['oracle'],)*2)

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            eliminate({'A':[0]}, [('A', lambda _:inf)])
