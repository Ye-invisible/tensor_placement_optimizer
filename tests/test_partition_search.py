from types import SimpleNamespace as Obj
from unittest import TestCase

from tensor_placement_optimizer.partition_search import block_boundaries, best_partition


class PartitionTests(TestCase):
    def setUp(self):
        ops = [Obj(id=v, outputs=(v,), kind=Obj(value="map")) for v in "abc"]
        self.session = Obj(
            request=Obj(overrides=Obj(force_cuts=(), forbid_cuts=())),
            source=Obj(program=Obj(operations=ops, result_values=("c",))),
            cut_candidates=[Obj(value_id=v, accepted=True, consumer_ids=(w,))
                            for v, w in zip("ab", "bc")])

    def test_chain(self):
        self.assertEqual(block_boundaries(self.session), ())

    def test_blocks_never_reopened(self):
        ops = self.session.source.program.operations
        ops[0].kind.value = ops[2].kind.value = "contraction"
        boundaries = block_boundaries(self.session)
        self.assertEqual(boundaries, ("b",))
        trials = best_partition(boundaries, lambda c: (Obj(total_latency_ns=1), None, None))[-1]
        self.assertEqual([t["cuts"] for t in trials], [("b",), ()])

    def test_feedback(self):
        def solve(cuts):
            return Obj(total_latency_ns=len(cuts)), None, None
        trials = best_partition(tuple("abcd"), solve, forced=("a",), limit=3)[-1]
        self.assertEqual([t["cuts"] for t in trials], [tuple("abcd"), ("a",), ("a","b")])
        self.assertEqual(len(best_partition(tuple("abc"), solve)[-1]), 8)

    def test_branch_and_reduction(self):
        self.session.cut_candidates[0].consumer_ids = ("b", "c")
        self.assertEqual(block_boundaries(self.session), ("a",))
        self.session.source.program.operations[-1].kind.value = "reduce"
        self.assertEqual(block_boundaries(self.session), ("a", "b"))

    def test_overrides(self):
        self.session.request.overrides = Obj(force_cuts=("b",), forbid_cuts=("a",))
        self.assertEqual(block_boundaries(self.session), ("b",))

    def test_selection(self):
        def solve(cuts):
            if not cuts:
                raise ValueError("no feasible physical transition for segment_0")
            return Obj(total_latency_ns=3 if cuts == ("b",) else 7), None, cuts
        result, _, model, cuts, trials = best_partition(("a","b"), solve)
        self.assertEqual((result.total_latency_ns, model, cuts), (3, ("b",), ("b",)))
        self.assertIn("error", trials[1])
