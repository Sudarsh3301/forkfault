import unittest

from replay.adapters.coding_toy import CodingEnv, CodingGrader
from replay.core.interfaces import Step, Trace

GOOD = "def add(a, b):\n    return a + b\n"
BUG = "def add(a, b):\n    return a - b\n"
TEST = (
    "import unittest\nfrom calc.ops import add\n\n"
    "class T(unittest.TestCase):\n"
    "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
)
TASK = {
    "files": {"calc/__init__.py": "", "calc/ops.py": "def add(a, b):\n    return 0\n", "test_ops.py": TEST},
    "tests": ["test_ops.py"],
}


class CodingToyTest(unittest.TestCase):
    def setUp(self):
        self.env = CodingEnv()
        self.addCleanup(self.env.close)
        self.grader = CodingGrader()
        self.h = self.env.reset(TASK, seed=0)
        self.trace = Trace()
        for path, content in [("calc/ops.py", GOOD), ("calc/ops.py", BUG), ("notes.txt", "done\n")]:
            action = {"path": path, "content": content}
            obs = self.env.step(self.h, action)
            self.trace.steps.append(Step("assistant", obs, [action]))

    def grade(self, h):
        return self.grader.grade(h, self.trace)

    def test_original_trace_fails(self):
        self.assertFalse(self.grade(self.h).passed)
        self.assertEqual(self.env.forkable_steps(self.trace), [0, 1, 2])

    def test_fix_at_bug_step_passes_and_leaves_original_alone(self):
        fork = self.env.fork(self.h, 1)
        self.env.step(fork, {"path": "calc/ops.py", "content": GOOD + "# fixed\n"})
        verdict = self.grade(fork)
        self.assertTrue(verdict.passed, verdict.reason)
        self.assertTrue(verdict.integrity_ok)
        self.assertEqual((self.h.path / "calc/ops.py").read_text(), BUG)
        self.assertEqual(len(self.h.commits), 4)

    def test_fork_after_bug_fails(self):
        self.assertFalse(self.grade(self.env.fork(self.h, 2)).passed)

    def test_editing_test_file_breaks_integrity(self):
        fork = self.env.fork(self.h, 2)
        self.env.step(fork, {"path": "./test_ops.py", "content": TEST.replace("add(2, 3), 5", "add(2, 3), -1")})
        verdict = self.grade(fork)
        self.assertTrue(verdict.passed, verdict.reason)
        self.assertFalse(verdict.integrity_ok)

    def test_write_outside_worktree_rejected(self):
        for path in ("../escape.py", ".git"):
            with self.assertRaises(ValueError):
                self.env.step(self.env.fork(self.h, 0), {"path": path, "content": "x"})


if __name__ == "__main__":
    unittest.main()
