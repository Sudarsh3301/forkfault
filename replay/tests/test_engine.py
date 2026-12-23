"""make_rollout and label_trace on the scripted retail task. No LLM call.

    local/tau2-env/Scripts/python -m unittest replay.tests.test_engine -v
"""
import unittest
from types import SimpleNamespace as NS

from replay.adapters.tau2_env import Tau2Env, Tau2Grader
from replay.core.engine import make_rollout
from replay.labels.label import label_trace
from replay.tests.test_tau2_env import GOOD, ScriptedUser, original_run, policy

FIXES = {2: "FIX: write the address the user gave.", 4: "Tell the user it is done."}


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.env = Tau2Env(ScriptedUser)
        h = original_run(self.env)
        self.addCleanup(self.env.close, h)
        self.trace = self.env.trace(h)
        self.forks = []
        fork = self.env.fork

        self.forked_at = []

        def tracked(*args, **kw):
            self.forked_at.append(args[1])
            self.forks.append(fork(*args, **kw))
            return self.forks[-1]

        self.env.fork = tracked
        self.rollout = make_rollout(self.env, Tau2Grader(), policy, FIXES)

    def test_arms(self):
        self.assertFalse(self.rollout(self.trace, 2, "null", 0))
        self.assertTrue(self.rollout(self.trace, 2, "plan", 0))
        self.assertFalse(self.rollout(self.trace, 2, "placebo", 0))
        self.assertFalse(self.rollout(self.trace, 2, "resample", 0))
        self.assertTrue(self.rollout(self.trace, 4, "wrong_step", 0, plan_step=2))
        self.assertEqual(self.forked_at[-1], 4)
        for bad in (1, 2):  # a user step; the plan step itself
            with self.assertRaises(AssertionError):
                self.rollout(self.trace, bad, "wrong_step", 0, plan_step=2)
        self.assertTrue(all(f.orch is None for f in self.forks), "forks not closed")

    def test_swap_arm(self):
        gold = NS(name="modify_pending_order_address", arguments=GOOD)
        rollout = make_rollout(self.env, Tau2Grader(), policy, {}, swaps={2: gold})
        self.assertTrue(rollout(self.trace, 2, "swap", 0))
        self.assertIsNone(rollout(self.trace, 4, "swap", 0))
        self.assertEqual(self.forked_at, [2], "no fork when not applicable")
        self.assertTrue(all(f.orch is None for f in self.forks), "forks not closed")

    def test_label_trace_end_to_end(self):
        result = label_trace(self.trace, [2, 4], len(self.trace.steps), self.rollout)
        self.assertEqual((result["label"], result["reason"]), (2, None), result)
        self.assertEqual(result["soft"][2]["p_plan"], 1.0)
        self.assertEqual(result["soft"][2]["p_null"], 0.0)
        self.assertEqual(len(self.forks), result["rollouts"])
        self.assertTrue(all(f.orch is None for f in self.forks), "forks not closed")


if __name__ == "__main__":
    unittest.main()
