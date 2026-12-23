"""A resumed run keeps the steps already spent. No LLM call.

Run with the tau2 environment from the repository root:
    local/tau2-env/Scripts/python -m unittest replay.tests.test_resume_budget -v
"""

import unittest
from unittest.mock import MagicMock

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.data_model.tasks import InitialState
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.orchestrator.orchestrator import Orchestrator, Role


def say(cls, role, text):
    return cls(role=role, content=text)


def two_reads():
    calls = [
        ToolCall(id=f"c{i}", name="list_all_product_types", arguments={})
        for i in range(2)
    ]
    return AssistantMessage(role="assistant", tool_calls=calls)


def make(task, agent_replies=(), user_replies=(), max_steps=200):
    agent, user = MagicMock(), MagicMock()
    for party, replies in ((agent, agent_replies), (user, user_replies)):
        party.get_init_state.return_value = None
        party.generate_next_message.side_effect = [(m, None) for m in replies]
        party.is_stop.return_value = False
    return Orchestrator(
        domain="retail",
        agent=agent,
        user=user,
        environment=get_environment(),
        task=task,
        max_steps=max_steps,
    )


class ResumeBudget(unittest.TestCase):
    def test_resumed_count_equals_live_count(self):
        task = get_tasks(None)[0].model_copy(deep=True)
        task.initial_state = None
        live = make(
            task,
            agent_replies=[two_reads(), say(AssistantMessage, "assistant", "done")],
            user_replies=[
                say(UserMessage, "user", "hi"),
                say(UserMessage, "user", "ok"),
            ],
        )
        live.initialize()
        self.assertEqual(live.step_count, 0)

        # Check after every step, covering histories that end in each kind of message.
        for _ in range(5):
            live.step()
            # trajectory, not get_trajectory(): the scripted messages are built up
            # front, so their timestamps do not give the order they were sent in.
            resumed_task = task.model_copy(deep=True)
            resumed_task.initial_state = InitialState(
                message_history=list(live.trajectory)
            )
            resumed = make(resumed_task)
            if live.to_role == Role.ENV:
                # set_state rejects a history that ends on an unanswered call.
                with self.assertRaises(ValueError):
                    resumed.initialize()
                continue
            resumed.initialize()
            self.assertEqual(resumed.step_count, live.step_count)
        # user, agent tool call, one batch of two tool results, agent, user
        self.assertEqual(live.step_count, 5)


if __name__ == "__main__":
    unittest.main()
