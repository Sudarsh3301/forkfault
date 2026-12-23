import unittest

from replay.labels.candidates import candidates, expand, from_entropy, from_tagger
from replay.labels.label import SWAP_ARMS, label_trace, stable


def world(fixable=(), null=lambda seed: False, placebo=lambda t, seed: False, calls=None):
    def rollout(trace, step, arm, seed, **kw):
        if calls is not None:
            calls.append((step, arm, seed, kw))
        if arm == "plan":
            return step in fixable
        if arm == "null":
            return null(seed)
        if arm == "placebo":
            return placebo(step, seed)
        return False
    return rollout


def run(rollout, cands=(1, 2, 3, 4), n=12):
    return label_trace("trace", list(cands), n, rollout, forkable_steps=range(1, n))


class CandidateTests(unittest.TestCase):
    def test_expand_and_dedup(self):
        self.assertEqual(expand([5, 4, 1, 5]), [0, 1, 2, 3, 4, 5])
        self.assertEqual(expand([0, 9]), [0, 7, 8, 9])

    def test_sources(self):
        self.assertEqual(from_tagger([.1, .9, .2, .9], k=2), [1, 3])
        # 0.4 is excluded; write weighting beats a higher raw entropy
        h = [.4, 1.0, .7, .5, .9, .41]
        types = ["write", "read", "write", "communicate", "read", "read"]
        self.assertEqual(from_entropy(h, types), [2, 1, 4, 3])

    def test_union(self):
        self.assertEqual(candidates([0] * 5 + [1], [1.0] + [0] * 5, ["read"] * 6, tagger_k=1),
                         [0, 3, 4, 5])


class LabelTests(unittest.TestCase):
    def test_only_step_3_fixable(self):
        r = run(world(fixable={3}))
        self.assertEqual((r["label"], r["reason"], r["rescuing"]), (3, None, [3]))
        s = r["soft"][3]
        self.assertEqual((s["p_plan"], s["p_null"], s["p_placebo"], s["p_wrong"],
                          s["p_resample"], s["n_samples"]), (1, 0, 0, 0, 0, 4))

    def test_null_too_high(self):
        r = run(world(fixable={3}, null=lambda seed: seed != 4))
        self.assertEqual((r["label"], r["reason"]), (None, "null_too_high"))

    def test_two_rescuing_steps(self):
        r = run(world(fixable={2, 4}))
        self.assertEqual((r["label"], r["rescuing"]), (2, [2, 4]))

    def test_latest_rule(self):
        r = label_trace("trace", [1, 2, 3, 4], 12, world(fixable={1, 2, 4}),
                        forkable_steps=range(1, 12), rule="latest")
        self.assertEqual((r["label"], r["rescuing"]), (4, [2, 4]))

    def test_placebo_as_good_as_plan(self):
        r = run(world(fixable={3}, placebo=lambda t, seed: t == 3))
        self.assertEqual((r["label"], r["reason"]), (None, "placebo_matches_plan"))

    def test_nothing_fixable(self):
        self.assertEqual(run(world())["reason"], "no_fixable_step")
        self.assertEqual(run(world(), cands=())["reason"], "no_candidates")

    def test_rollout_count_and_wrong_step(self):
        calls = []
        r = run(world(fixable={3}, calls=calls))
        # screen 4 candidates x 5 arms, confirm 2 x 5 arms x 4
        self.assertEqual(r["rollouts"], 60)
        self.assertEqual(len(calls), 60)
        wrong = [(step, kw["plan_step"]) for step, arm, _, kw in calls if arm == "wrong_step"]
        self.assertTrue(all(step not in (1, 2, 3, 4) for step, _ in wrong))
        self.assertIn((r["soft"][3]["wrong_step"], 3), wrong)

    def test_no_non_candidate_step(self):
        r = run(world(fixable={3}), n=5, cands=range(5))
        self.assertEqual((r["label"], r["soft"][3]["p_wrong"], r["rollouts"]), (3, None, 52))
        self.assertTrue(r["soft"][3]["wrong_skipped"])
        self.assertEqual(sorted(r["wrong_skipped"]), [0, 1, 2, 3, 4])

    def test_wrong_step_is_forkable_far_and_later(self):
        steps = [2, 4, 6, 8, 10, 12]
        calls = []
        r = label_trace("trace", [4, 5, 6], 14, world(calls=calls), forkable_steps=steps)
        wrong = {(kw["plan_step"], step) for step, arm, _, kw in calls if arm == "wrong_step"}
        self.assertTrue(wrong)
        for t, s in wrong:
            self.assertTrue(s in steps and s not in (4, 5, 6) and s - t >= 3, (t, s))
        self.assertEqual(r["wrong_skipped"], {})
        # nothing later: an earlier step is used
        calls.clear()
        label_trace("trace", [12], 14, world(calls=calls), forkable_steps=steps)
        self.assertTrue(all(12 - step >= 3 for step, arm, *_ in calls if arm == "wrong_step"))
        with self.assertRaises(ValueError):
            label_trace("trace", [4], 14, world())

    def test_swap_against_null_only(self):
        calls = []

        def rollout(trace, step, arm, seed, **kw):
            calls.append(arm)
            return {"swap": step == 3, "null": False}[arm]

        r = label_trace("trace", [1, 3, 5], 12, rollout, arms=SWAP_ARMS, fix="swap")
        self.assertEqual((r["label"], r["reason"], r["fix_arm"]), (3, None, "swap"))
        self.assertEqual(set(calls), {"swap", "null"})
        self.assertEqual(r["rollouts"], 3 * 2 + 2 * 2 * 4)  # screen 3 x 2 arms, confirm 2 x 2 arms x 4
        self.assertNotIn("wrong_skipped", r)
        nothing = label_trace("trace", [1, 3], 12, lambda *a, **k: None, arms=SWAP_ARMS, fix="swap")
        self.assertEqual((nothing["label"], nothing["reason"]), (None, "no_fixable_step"))
        with self.assertRaises(ValueError):
            label_trace("trace", [1], 12, rollout, arms=("swap",), fix="swap")

    def test_stability_filter(self):
        self.assertTrue(stable([False, False, False]))
        self.assertTrue(stable([True, True, True]))
        self.assertFalse(stable([False, True, False]))
        with self.assertRaises(ValueError):
            stable([True])


if __name__ == "__main__":
    unittest.main()
