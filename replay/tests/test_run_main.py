"""run.main end to end on one telecom task with a scripted policy and user. No LLM call."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.utils.utils import get_now

from replay.run import run


def policy(messages, temperature, seed):
    return AssistantMessage(role="assistant", content="Done.")


class User:
    """Speaks eight times, then stops."""

    def __init__(self, task, seed):
        pass

    def get_init_state(self, message_history=None):
        return sum(m.role == "user" for m in message_history or [])

    def generate_next_message(self, message, n):
        text = "###STOP###" if n >= 8 else "Still broken."
        return UserMessage(role="user", content=text, timestamp=get_now()), n + 1

    def set_seed(self, seed):
        pass

    def stop(self, message=None, state=None):
        pass


class RunTest(unittest.TestCase):
    def test_baseline_fork_and_label(self):
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(run, "make_policy", lambda *a, **k: policy), \
                mock.patch.object(run, "make_user_factory", lambda *a, **k: User):
            run.main(["--num-tasks", "1", "--fork-arms", "null,plan", "--label", "-k", "1",
                      "--out", out])
            rows = {p.stem: [json.loads(x) for x in p.read_text().splitlines()]
                    for p in Path(out).glob("*.jsonl")}
        self.assertFalse(rows["baselines"][0]["passed"])
        label = rows["labels"][0]
        self.assertNotIn("error", label)
        self.assertTrue(label["candidates"])
        self.assertGreater(label["rollouts"], 0)
        self.assertEqual(len(rows["rollouts"]), 2 + label["rollouts"])

    def test_localise_and_null_check_from_saved_baselines(self):
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(run, "make_policy", lambda *a, **k: policy), \
                mock.patch.object(run, "make_user_factory", lambda *a, **k: User):
            read = lambda d, name: [json.loads(x) for x in (Path(d) / f"{name}.jsonl").read_text().splitlines()]
            flags = ["--num-tasks", "1", "--localise", "--null-check", "-k", "2"]
            run.main([*flags, "--out", out])
            again = str(Path(out) / "again")
            run.main([*flags, "--out", again, "--from-baselines", str(Path(out) / "baselines.jsonl")])
            for d in (out, again):
                null, loc = read(d, "nullcheck"), read(d, "localise")
                self.assertEqual([r["passed"] for r in null], [False, False])
                self.assertTrue(all(r["step"] > 0 for r in null))
                self.assertNotIn("error", loc[-1])
                self.assertEqual(loc[-1]["position"], "null")
                t = loc[-1]["t"]
                by_position = {r["position"]: r for r in loc[:-1]}
                self.assertEqual(by_position[0]["step"], t)
                self.assertLess(by_position[-3]["step"], t)
                self.assertGreater(by_position[3]["step"], t)
                self.assertEqual({r["fix"] for r in loc}, {loc[0]["fix"]})
                self.assertEqual(len(read(d, "rollouts")), len(null) + 2 * len(loc))


if __name__ == "__main__":
    unittest.main()
