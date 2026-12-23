import unittest
from types import SimpleNamespace as NS

from replay.core.interfaces import Step, Trace
from replay.run.plans import make_fixes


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


if __name__ == "__main__":
    unittest.main()
