"""Does Environment.set_state rebuild telecom agent DB and user (device) DB from a message history? No model call.

For 10 train tasks (or the number given as argument): apply the gold write actions (agent and user side) one at a
time, hashing both DBs after each; then restore every prefix into a fresh environment and compare hashes. "masked"
repeats the agent-DB comparison with random bill ids (uuid4 in _apply_one_time_charge) replaced by a constant.

    local/tau2-env/Scripts/python -m replay.checks.check_set_state_telecom
"""

import json
import re
import sys

from loguru import logger

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.telecom.environment import get_environment, get_tasks

logger.remove()


def gold_writes(env, task):
    criteria = task.evaluation_criteria
    return [
        a
        for a in (criteria.actions or [] if criteria else [])
        if env._has_tool(a.name) and env._is_mutating_tool(a.name)
    ]


def hashes_of(env):
    masked = re.sub(r"\bB[0-9a-f]{8}\b", "B*", json.dumps(env.tools.db.model_dump(mode="json"), sort_keys=True))
    return env.get_db_hash(), env.get_user_db_hash(), masked


def restored(task, history):
    env = get_environment()
    init = task.initial_state
    env.set_state(
        init.initialization_data if init else None,
        init.initialization_actions if init else None,
        history,
    )
    return env


def main(limit=10):
    probe = get_environment()
    tasks = [t for t in get_tasks("train") if gold_writes(probe, t)][:limit]
    total = agent_ok = user_ok = masked_ok = errors = strict = unchanged = 0
    reads = reads_changed = 0
    by_side = {"assistant": 0, "user": 0}
    print("task  writes(agent/user)  prefix k=1..n  [A=agent DB differs, M=differs even masked, U=user DB differs]")
    for n, task in enumerate(tasks):
        env = restored(task, [])
        # A gold history has no reads, but set_state skips them, so check that no-argument reads change neither DB.
        for kit in (env.tools, env.user_tools):
            for name in kit.get_tools():
                if not env._is_mutating_tool(name) and not kit.get_tools()[name].params.model_fields:
                    before = hashes_of(env)
                    env.get_response(ToolCall(id="r", name=name, arguments={}, requestor="user" if kit is env.user_tools else "assistant"))
                    reads += 1
                    reads_changed += hashes_of(env) != before
        history, expected = [], []
        writes = gold_writes(env, task)
        for i, action in enumerate(writes):
            call = ToolCall(id=f"w{i}", name=action.name, arguments=action.arguments, requestor=action.requestor)
            by_side[action.requestor] += 1
            before = hashes_of(env)[:2]
            result = env.get_response(call)
            unchanged += hashes_of(env)[:2] == before
            errors += result.error
            cls = UserMessage if action.requestor == "user" else AssistantMessage
            # Round-trip through JSON, as a saved history would be.
            history += [
                cls.model_validate_json(cls(role=action.requestor, tool_calls=[call]).model_dump_json()),
                ToolMessage.model_validate_json(result.model_dump_json()),
            ]
            expected.append(hashes_of(env))

        row = []
        for k, (agent, user, masked) in enumerate(expected, 1):
            total += 1
            try:
                got = hashes_of(restored(task, history[: 2 * k]))
            except ValueError as e:
                strict += 1
                row.append("STRICT-FAIL")
                print(f"task {task.id} k={k}: {e}")
                continue
            agent_ok += got[0] == agent
            user_ok += got[1] == user
            masked_ok += got[2] == masked
            bad = "A" * (got[0] != agent) + "M" * (got[2] != masked) + "U" * (got[1] != user)
            row.append(bad or "ok")
        sides = [a.requestor for a in writes]
        print(f"{n:>3} {sides.count('assistant')}/{sides.count('user')}  {' '.join(row)}  {task.id}")
    print(
        f"{len(tasks)} tasks, {total} prefixes (gold writes: agent {by_side['assistant']}, user {by_side['user']}): "
        f"agent DB {agent_ok}/{total}, agent DB masked {masked_ok}/{total}, user DB {user_ok}/{total}, "
        f"strict failures {strict}, gold writes returning error {errors}, leaving both hashes unchanged {unchanged}; "
        f"no-argument reads changing a DB {reads_changed}/{reads}"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
