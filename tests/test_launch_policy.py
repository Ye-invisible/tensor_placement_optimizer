import unittest
from tensor_placement_optimizer.launch_policy import Coverage, candidates, choose, eligible


class LaunchPolicyTest(unittest.TestCase):
    def test_layout_loss_or_unknown(self):
        for proof in (Coverage({1,2},{1},True), Coverage({1},{1}), Coverage(set(),set(),True)):
            self.assertFalse(eligible("F", {(0,1):proof}))

    def test_joint_proof(self):
        proof = Coverage({1,2},{1,2,3},True)
        coverage = {(0,1):proof,(1,2):proof}
        self.assertNotIn("FF", list(candidates(3,coverage)))
        rows = {"F0":dict(ns=4,queries=2),"11":dict(ns=5,queries=4)}
        self.assertEqual(choose(rows,coverage)["plan"],"F0")
        self.assertEqual(choose(rows,{})["plan"],"11")

    def test_cost_and_failure(self):
        result=choose({"00":dict(error="invalid",queries=3),"01":dict(ns=4,queries=1),
                       "11":dict(ns=4,queries=5)}, {})
        self.assertEqual(result["actions"],["Connect","Cut"])
        self.assertEqual(result["total_dp_queries"],9)
