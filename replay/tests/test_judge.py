import unittest

from replay.judge import near, parse, render


class JudgeTest(unittest.TestCase):
    def test_parse_snaps_to_agent_turns(self):
        steps = [2, 4, 6, 8]
        self.assertEqual(parse('{"turn": 6}', steps), (6, True))
        self.assertEqual(parse('{"turn": 7}', steps), (6, False))   # nearest agent turn, marked invalid
        self.assertEqual(parse("no idea", steps), (None, False))

    def test_near_is_one_agent_turn(self):
        steps = [2, 4, 6, 8]
        self.assertTrue(near(4, 6, steps))
        self.assertFalse(near(2, 6, steps))
        self.assertFalse(near(None, 6, steps))

    def test_render_shows_calls(self):
        row = {"messages": [{"i": 0, "role": "assistant", "content": "hi"},
                            {"i": 1, "role": "assistant", "content": "", "tool_calls": [{"name": "f", "arguments": {"a": 1}}]}]}
        self.assertIn('[turn 1] agent: CALL f({"a": 1})', render(row))


if __name__ == "__main__":
    unittest.main()
