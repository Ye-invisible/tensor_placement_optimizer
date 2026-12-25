import unittest
from itertools import product
from test_dag_oracle import Toy, P, MOVE
from tensor_placement_optimizer.io import parse_problem
from tensor_placement_optimizer.physical_dp import optimize_physical_placements, semantic_inheritance


class TestSemanticInheritance(unittest.TestCase):
    def setUp(self):
        self.edges = dict(A='X', B='A', C='B', D='AC', E='D')
        self.problem = parse_problem(dict(
            schema_version=1, graph_inputs=['X'], graph_outputs=['E'],
            initial_placements={'X': P[0].to_dict()},
            tensors=[dict(id=y,shape={'M': 1},dtype='bf16') for y in 'XABCDE'],
            kernels=[dict(id=y,operation='toy',inputs=list(xs),outputs=[y])
                     for y,xs in self.edges.items()]))
        self.kinds = dict(A=('map',), B=('contraction',), C=('map','cast'),
                          D=('map',), E=('map','reduction'))

    def test_deepest_only_and_preserve_stages(self):
        self.assertEqual(semantic_inheritance(self.problem,self.kinds),{'C':'B','D':'C'})
        costs = dict(A=[1,50,50],B=[50,1,50],C=[50,1,50],D=[50,1,50],E=[50,50,1])
        toy = Toy(costs,10)
        layers=[]
        r=optimize_physical_placements(self.problem,toy,toy,semantic_kinds=self.kinds,
            initial_input_policy='preplaced',layer_statistics=layers)
        self.assertEqual([x['inherited_inputs'] for x in layers],[[],[],['B'],['C'],[]])
        self.assertEqual([x.kernel_id for x in r.decisions],list(self.edges))
        def cost(a,b,e):
            pos=dict(X=a,A=a,B=b,C=b,D=b,E=e)
            return sum(costs[y][pos[y]]+sum(MOVE[pos[x]][pos[y]] for x in xs)
                       for y,xs in self.edges.items())
        self.assertEqual(r.total_latency_ns,min(cost(*v) for v in product(range(3),repeat=3)))

    def test_modes_exclusive(self):
        toy=Toy({},10)
        with self.assertRaisesRegex(ValueError,'one inheritance'):
            optimize_physical_placements(self.problem,toy,toy,semantic_kinds=self.kinds,inherit_only=True)
