"""A run saved as JSON and rebuilt with from_messages forks and grades like the live run. No LLM call."""
import unittest

from replay.adapters.tau2_env import Tau2Env, Tau2Grader
from replay.tests.test_tau2_env import GOOD, ScriptedUser, original_run, say, write


class FromMessagesTest(unittest.TestCase):
    def test_saved_run_forks_like_the_live_run(self):
        env, grader = Tau2Env(ScriptedUser), Tau2Grader()
        live = original_run(env)
        saved = [m.model_dump(mode="json", exclude={"raw_data"}) for m in live.orch.trajectory]
        loaded = env.from_messages("17", saved, live.seed)
        self.assertTrue(env.done(loaded))
        self.assertEqual([s.role for s in env.trace(loaded).steps], [s.role for s in env.trace(live).steps])
        step = env.forkable_steps(env.trace(live))[0]
        for h in (live, loaded):
            f = env.fork(h, step)
            env.step(f, write(GOOD))
            env.step(f, say("Done."))
            self.assertTrue(grader.grade(f, env.trace(f)).passed)
            env.close(f)
        env.close(live), env.close(loaded)


if __name__ == "__main__":
    unittest.main()
