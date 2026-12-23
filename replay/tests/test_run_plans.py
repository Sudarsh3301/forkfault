import unittest
from types import SimpleNamespace as NS

from replay.core.interfaces import Step, Trace
from replay.run.plans import (make_fixes, make_swaps, next_action, next_write, swap_candidates,
                              wrong_write_steps)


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

    def test_write_swaps_skip_unmatched_reads_and_find_wrong_writes(self):
        writes = {"cancel_order", "exchange_items"}
        gold = [action("assistant", "find_user_by_email", email="a@b"),  # agent used name+zip instead
                action("assistant", "exchange_items", order_id="#1", item_ids=["x", "y"]),
                action("assistant", "cancel_order", order_id="#2")]
        task = NS(evaluation_criteria=NS(actions=gold))
        calls = lambda name, **args: [{"name": name, "arguments": args}]
        trace = Trace([Step("assistant", "hi"),
                       Step("assistant", tool_calls=calls("find_user_by_name_zip", zip="1")),
                       Step("assistant", tool_calls=calls("exchange_items", order_id="#1", item_ids=["y", "x"])),
                       Step("assistant", tool_calls=calls("cancel_order", order_id="#3")),  # wrong order
                       Step("assistant", "done")])
        self.assertIs(next_action(task, trace, 2), gold[0])  # the read stays "next" for good
        self.assertIs(next_write(task, trace, 2, writes), gold[1])
        self.assertIs(next_write(task, trace, 3, writes), gold[2])  # item order does not matter
        self.assertEqual(wrong_write_steps(task, trace, writes), [3])
        self.assertEqual(make_swaps(task, trace, [2, 3, 4], writes), {2: gold[1], 3: gold[2], 4: gold[2]})
        self.assertEqual(swap_candidates(task, trace, [1, 2, 3, 4], writes, n=1), [3, 4])

    def test_swap_matches_the_write_the_agent_attempted(self):
        writes = {"cancel_order", "return_items"}
        gold = [action("assistant", "return_items", order_id="#1"), action("assistant", "cancel_order", order_id="#2")]
        task = NS(evaluation_criteria=NS(actions=gold))
        trace = Trace([Step("assistant", "hi"),
                       Step("assistant", tool_calls=[{"name": "cancel_order", "arguments": {"order_id": "#9"}}]),
                       Step("assistant", "anything else?")])
        self.assertIs(next_write(task, trace, 1, writes), gold[1])  # the wrong cancel gets the gold cancel
        self.assertIs(next_write(task, trace, 2, writes), gold[0])  # a text turn gets the first missing write


if __name__ == "__main__":
    unittest.main()
