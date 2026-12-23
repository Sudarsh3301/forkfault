"""Does Environment.set_state rebuild the retail DB from a message history? No model call.

For 10 retail tasks (or the number given as argument): apply the gold write actions one at a time, hashing the DB after
each; then restore every prefix into a fresh environment and compare hashes.

    local/tau2-env/Scripts/python -m replay.checks.check_set_state
"""

import sys

from loguru import logger

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage
from tau2.domains.retail.environment import get_environment, get_tasks

logger.remove()


def gold_writes(env, task):
    criteria = task.evaluation_criteria
    return [
        a
        for a in (criteria.actions or [] if criteria else [])
        if env._has_tool(a.name) and env._is_mutating_tool(a.name)
    ]


def main(limit=10):
    probe = get_environment()
    tasks = [t for t in get_tasks(None) if gold_writes(probe, t)][:limit]
    total = matched = errors = unchanged = 0
    print("task  writes  prefix results (k=1..n)")
    for task in tasks:
        env = get_environment()
        previous = env.get_db_hash()
        history, hashes = [], []
        for i, action in enumerate(gold_writes(env, task)):
            call = ToolCall(
                id=f"w{i}",
                name=action.name,
                arguments=action.arguments,
                requestor=action.requestor,
            )
            result = env.get_response(call)
            errors += result.error
            # Round-trip through JSON, as a saved history would be.
            history += [
                AssistantMessage.model_validate_json(
                    AssistantMessage(
                        role="assistant", tool_calls=[call]
                    ).model_dump_json()
                ),
                ToolMessage.model_validate_json(result.model_dump_json()),
            ]
            digest = env.get_db_hash()
            unchanged += digest == previous
            previous = digest
            hashes.append(digest)

        row = []
        for k, expected in enumerate(hashes, 1):
            fresh = get_environment()
            total += 1
            try:
                fresh.set_state(None, None, history[: 2 * k])  # strict=True default
                ok = fresh.get_db_hash() == expected
                matched += ok
                row.append("match" if ok else "MISMATCH")
            except ValueError as e:
                row.append("STRICT-FAIL")
                print(f"task {task.id} k={k}: {e}")
        print(f"{task.id:>4}  {len(hashes):>6}  {' '.join(row)}")
    print(
        f"{len(tasks)} tasks, {matched}/{total} prefixes matched, "
        f"{errors} gold writes returned an error, {unchanged} writes left the hash unchanged"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
