"""Compare fixed-order physical DP with full placement enumeration."""
import json
import random
import unittest
from itertools import product

from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.model import Placement, PhysicalKernelCostResult, TransitionCostEstimate
from tensor_placement_optimizer.physical_dp import optimize_physical_placements

P = tuple(Placement("toy", name) for name in "CMN")
MOVE = ((0, 10, 10), (10, 0, 20), (10, 20, 0))
# Each string lists predecessors. Outputs are A, B, C, ... in order.
GRAPHS = {
    "chain": ("X", "A", "B"),
    "diamond": ("X", "A", "A", "BC"),
    "skip": ("X", "A", "B", "AC"),
    "fork": ("X", "A", "A", "B", "CD"),
}


class Toy:
    def __init__(self, costs, cap):
        self.costs = costs
        self.cap = cap

    def placements_for(self, tensor):
        return P

    def validate_live_state(self, tensors, placements, artifacts=None):
        return list(placements.values()).count(P[0]) <= self.cap

    def estimate_transition(self, kernel, tensors, inventory, artifacts, selected):
        return TransitionCostEstimate("supported", sum(
            MOVE[P.index(inventory[x])][P.index(p)] for x, p in selected.items()
        ))

    def evaluate_fixed_inputs(self, kernel, tensors, inventory, artifacts, selected):
        if len(set(selected.values())) != 1:
            return (PhysicalKernelCostResult(False),)
        dest = next(iter(selected.values()))
        cost = self.costs[kernel.id][P.index(dest)]
        cost += self.estimate_transition(kernel, tensors, inventory, artifacts, selected).lower_bound_ns
        # The source remains available to later consumers.
        return (PhysicalKernelCostResult(
            True, cost, ((kernel.id, dest),),
            retained_input_placements=tuple((x, inventory[x]) for x in kernel.inputs),
        ),)


def check(name, costs, cap):
    deps = GRAPHS[name]
    nodes = "ABCDE"[:len(deps)]
    inputs = dict(zip(nodes, deps))
    # Independent oracle: enumerate full assignments, charge nodes and edges
    # once each. A value crosses a cut iff a future edge needs it.
    cuts = [set(nodes[:i]) & set(''.join(deps[i:]) + nodes[-1])
            for i in range(1, len(nodes)+1)]
    feasible = {}
    for plan in product(range(3), repeat=len(nodes)):
        pos = dict(zip(nodes, plan), X=0)
        if any(sum(pos[x] == 0 for x in cut) > cap for cut in cuts):
            continue
        feasible[plan] = tuple(costs[y][pos[y]] + sum(
            MOVE[pos[x]][pos[y]] for x in inputs[y]) for y in nodes)
    best = min(map(sum, feasible.values()))
    problem = parse_problem(dict(
        schema_version=1, graph_inputs=['X'], graph_outputs=[nodes[-1]],
        initial_placements={'X': P[0].to_dict()},
        tensors=[dict(id=y, shape={'M': 1}, dtype='bf16') for y in 'X'+nodes],
        kernels=[dict(id=y, operation='toy', inputs=list(inputs[y]), outputs=[y]) for y in nodes],
    ))
    toy = Toy(costs, cap)
    # For this toy model each output equals its requested input placement.
    # Restrict every producer-consumer edge within a group, including skips.
    for groups in ((0,)*len(nodes), tuple(i//2 for i in range(len(nodes)))):
        edges = [(nodes.index(x), i) for i, dep in enumerate(deps)
                 for x in dep if x != 'X' and groups[nodes.index(x)] == groups[i]]
        expected = min(sum(cost) for plan, cost in feasible.items()
                       if all(plan[a] == plan[b] for a,b in edges))
        result = optimize_physical_placements(problem, toy, toy, kernel_groups=groups,
                                              transition_preselection=True)
        assert result.total_latency_ns == expected
    summary = dict(graph=name, cap=cap, costs=costs, feasible=len(feasible), oracle=best)
    for mode, options in [
        ('exact', {}),
        ('mapping', dict(transition_preselection=True, mapping_baseline_pruning=True)),
        ('pruned', dict(transition_preselection=True,
                        upper_bound_ns=sum(next(iter(feasible.values()))))),
        ('beam1', dict(max_labels_per_stage=1)),
        ('beam4', dict(max_labels_per_stage=4)),
    ]:
        layers = []
        result = optimize_physical_placements(problem, toy, toy, layer_statistics=layers, **options)
        assert [set(l['live_after']) for l in layers] == cuts
        assert [r.kernel_id for r in result.decisions] == list(nodes)
        plan = tuple(P.index(dict(r.output_placements)[r.kernel_id]) for r in result.decisions)
        pos = dict(zip(nodes, plan), X=0)
        for r in result.decisions:
            assert dict(r.source_input_placements) == {x: P[pos[x]] for x in inputs[r.kernel_id]}
            assert dict(r.selected_input_placements) == {x: P[pos[r.kernel_id]] for x in inputs[r.kernel_id]}
        assert tuple(r.latency_ns for r in result.decisions) == feasible[plan]
        assert sum(feasible[plan]) == result.total_latency_ns >= best
        if mode in ('exact', 'pruned'):
            assert result.total_latency_ns == best, (summary, mode, plan)
        summary[mode] = result.total_latency_ns
        summary[mode+'_queries'] = result.stats.cost_queries
        summary[mode+'_path'] = ''.join('CMN'[v] for v in plan)
    return summary


def cases():
    for name, deps in GRAPHS.items():
        nodes = 'ABCDE'[:len(deps)]
        for seed in range(20):
            rng = random.Random(seed)
            costs = {x: [rng.randint(1, 50) for _ in P] for x in nodes}
            for cap in (1, 3):
                yield check(name, costs, cap)


class DagTest(unittest.TestCase):
    def test_serial_diamond(self):
        costs = {n: [v]*3 for n, v in zip('ABCD', [10,20,30,5])}
        self.assertEqual(check('diamond', costs, 3)['exact'], 65)

    def test_early_conversion_saves_a_later_transfer(self):
        costs = dict(A=[30, 40, 24], B=[18, 9, 12], C=[44, 1, 22])
        row = check("chain", costs, 1)
        self.assertEqual(row["oracle"], 50)
        self.assertEqual(row["pruned_path"], "CMM")

    def test_enumeration(self):
        rows = list(cases())
        self.assertEqual(len(rows), 160)
        self.assertTrue(any(r['beam1'] > r['oracle'] for r in rows))
        self.assertTrue(any(r['pruned_queries'] < r['exact_queries'] for r in rows))
        self.assertTrue(any(a['oracle'] > b['oracle'] for a,b in zip(rows[::2],rows[1::2])))


if __name__ == '__main__':
    print(json.dumps(list(cases()), indent=2))
