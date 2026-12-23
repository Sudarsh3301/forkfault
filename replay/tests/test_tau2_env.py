"""Tau2Env on retail task 17 with a scripted agent and user. No LLM call.

Run with the tau2 environment from the repository root:
    local/tau2-env/Scripts/python -m unittest replay.tests.test_tau2_env -v
"""
import unittest

from tau2.data_model.message import AssistantMessage, SystemMessage, ToolCall, UserMessage
from tau2.utils.utils import get_now

from replay.adapters.tau2_env import Tau2Env, Tau2Grader

GOOD = {"order_id": "#W8665881", "address1": "123 Elm Street", "address2": "Suite 641",
        "city": "Austin", "state": "TX", "country": "USA", "zip": "78712"}
BAD = {**GOOD, "address1": "999 Wrong Road"}


def write(args):
    call = ToolCall(id="w", name="modify_pending_order_address", arguments=args)
    return AssistantMessage(role="assistant", tool_calls=[call])


def say(text):
    return AssistantMessage(role="assistant", content=text)


def policy(messages, temperature, seed):
    """Repeats the original wrong write unless a system plan says FIX."""
    written = [c.arguments for m in messages if isinstance(m, AssistantMessage) for c in m.tool_calls or []]
    if GOOD not in written and any(isinstance(m, SystemMessage) and "FIX" in m.content for m in messages):
        return write(GOOD)
    return say("Done.") if written else write(BAD)


class ScriptedUser:
    """Asks once, then stops."""

    def __init__(self, task, seed):
        pass

    def get_init_state(self, message_history=None):
        return {"asked": any(m.role == "user" for m in message_history or [])}

    def generate_next_message(self, message, state):
        text = "###STOP###" if state["asked"] else "Please change my order's address."
        return UserMessage(role="user", content=text, timestamp=get_now()), {"asked": True}

    def set_seed(self, seed):
        pass

    def stop(self, message=None, state=None):
        pass


def original_run(env):
    h = env.reset("17", seed=0)
    env.step(h, write(BAD))
    env.step(h, say("Done."))
    return h


class Tau2EnvTest(unittest.TestCase):
    def setUp(self):
        self.env = Tau2Env(ScriptedUser)
        self.grader = Tau2Grader()
        self.h = original_run(self.env)
        self.addCleanup(self.env.close, self.h)
        self.trace = self.env.trace(self.h)

    def test_original_trace_fails(self):
        self.assertTrue(self.env.done(self.h))
        self.assertEqual([s.role for s in self.trace.steps],
                         ["assistant", "user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(self.env.forkable_steps(self.trace), [2, 4])
        self.assertFalse(self.grader.grade(self.h, self.trace).passed)

    def test_fix_on_fork_passes_and_leaves_original_alone(self):
        before = self.h.orch.environment.get_db_hash()
        fork = self.env.fork(self.h, 2)
        self.env.step(fork, write(GOOD))
        self.env.step(fork, say("Done."))
        verdict = self.grader.grade(fork, self.trace)
        self.assertTrue(verdict.passed, verdict.reason)
        self.assertEqual(self.h.orch.environment.get_db_hash(), before)
        self.assertEqual(len(self.h.orch.trajectory), 6)

    def test_fork_history_never_ends_on_a_tool_call(self):
        for i in self.env.forkable_steps(self.trace):
            last = self.env.fork(self.h, i).orch.trajectory[-1]
            self.assertIn(last.role, ("user", "tool"))
        for i in (0, 3):  # empty history; unanswered tool call
            with self.assertRaises(AssertionError):
                self.env.fork(self.h, i)

    def test_budget_carries_over(self):
        self.assertEqual(self.env.fork(self.h, 2).orch.step_count, 1)
        self.assertEqual(self.env.fork(self.h, 4).orch.step_count, 3)
        self.env.max_steps = 3
        self.assertTrue(self.env.done(self.env.fork(self.h, 4)))

    def test_close(self):
        fork = self.env.fork(self.h, 2)
        self.env.close(fork)
        self.env.close(fork)
        self.assertIsNone(fork.orch)
        self.assertIsNotNone(self.h.orch)


if __name__ == "__main__":
    unittest.main()
