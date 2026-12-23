import unittest
from types import SimpleNamespace as NS

from replay.core.interfaces import Step, Trace
from replay.run.plans import make_fixes, make_swaps, next_action


def action(requestor, name, **arguments):
    return NS(requestor=requestor, name=name, arguments=arguments)


class PlansTest(unittest.TestCase):
    def test_next_unperformed_gold_action(self):
        task = NS(evaluation_criteria=NS(actions=[
            action("user", "toggle_data"), action("assistant", "refuel_data", gb_amount=2.0)]))
        trace = Trace([Step("assistant", "hi"), Step("user", tool_calls=[{"name": "toggle_data", "arguments": {}}]),
                       Step("assistant", tool_calls=[{"name": "refuel_data", "arguments": {"gb_amount": 2.0}}])])
        fixes = make_fixes(task, trace, [0, 2, 3])
        self.assertIn("ask the user to toggle data", fixes[0])
        self.assertIn('call refuel_data with {"gb_amount": 2.0}', fixes[2])
        self.assertNotIn(3, fixes)  # everything done

    def test_next_action_skips_the_done_one_and_keeps_the_wrong_one(self):
        gold = [action("assistant", "look_up", id="a"), action("assistant", "refuel_data", gb_amount=2.0),
                action("user", "toggle_data")]
        task = NS(evaluation_criteria=NS(actions=gold))
        calls = lambda name, **args: [{"name": name, "arguments": args}]
        trace = Trace([Step("assistant", tool_calls=calls("look_up", id="a")),
                       Step("assistant", tool_calls=calls("refuel_data", gb_amount=5.0)),
                       Step("user", tool_calls=calls("refuel_data", gb_amount=2.0)),  # wrong requestor
                       Step("assistant", tool_calls=calls("refuel_data", gb_amount=2))])
        self.assertIs(next_action(task, trace, 3), gold[1])
        self.assertIs(next_action(task, trace, 4), gold[2])
        self.assertEqual(make_swaps(task, trace, [3, 4]), {3: gold[1]})  # the user's action is not swappable


if __name__ == "__main__":
    unittest.main()
