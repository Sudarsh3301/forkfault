"""Eligible task counts per domain: train split, has a gold WRITE action, no NL assertions, not tagger-leaked.

    local/tau2-env/Scripts/python -m replay.checks.count_eligible
"""

import ast
import importlib
import json
import os
from collections import Counter
from pathlib import Path

from loguru import logger

from tau2.environment.toolkit import ToolType

logger.remove()

LEAKED = {
    "retail": "0 14 22 29 31 34 40 48 49 52 63 71 77 85 94 102 106".split(),
    "airline": "2 3 5 6 8 11 12 13 15 20 22 23 25 26 29 31 35".split(),
}
APB = Path(os.environ.get("AGENTPROCESSBENCH_TAU2")  # default: sibling checkout of agent-failure-monitor
           or Path(__file__).parents[3] / "agent-failure-monitor/local/data/AgentProcessBench/tau2/test.jsonl")


def signature(ticket, actions, assertions):
    return json.dumps([ticket.strip(), actions, assertions], sort_keys=True)


def telecom_leaked(tasks):
    """Map AgentProcessBench telecom queries to task ids by ticket text, gold actions and env assertions."""
    if not APB.is_file():
        raise SystemExit(f"{APB} not found: set AGENTPROCESSBENCH_TAU2 to AgentProcessBench/tau2/test.jsonl")
    queries = {}
    for line in APB.open(encoding="utf-8"):
        row = json.loads(line)
        if row["data_source"] == "tau2_telecom":
            truth = row["ground_truth"]
            truth = ast.literal_eval(truth) if isinstance(truth, str) else truth
            queries[row["query_index"]] = (row["question"], truth)
    leaked, matches = [], Counter()
    for question, truth in queries.values():
        want = signature(
            question,
            [[a["name"], a["arguments"]] for a in truth["actions"] or []],
            [[a["func_name"], a["arguments"]] for a in truth["env_assertions"] or []],
        )
        hit = [
            t.id
            for t in tasks
            if signature(
                t.ticket or "",
                [[a.name, a.arguments] for a in t.evaluation_criteria.actions or []],
                [[a.func_name, a.arguments] for a in t.evaluation_criteria.env_assertions or []],
            )
            == want
        ]
        matches[len(hit)] += 1
        leaked += hit
    print(f"telecom leak mapping: {len(queries)} queries, task matches per query {dict(matches)}, ids {len(set(leaked))}")
    return leaked


def main():
    rows = []
    for domain in ["retail", "airline", "telecom"]:
        module = importlib.import_module(f"tau2.domains.{domain}.environment")
        env = module.get_environment()
        train = module.get_tasks("train")
        kits = [k for k in (env.tools, getattr(env, "user_tools", None)) if k is not None]

        def writes(task):
            criteria = task.evaluation_criteria
            return any(
                k.has_tool(a.name) and k.tool_type(a.name) == ToolType.WRITE
                for a in (criteria.actions or [] if criteria else [])
                for k in kits
            )

        with_writes = [t for t in train if writes(t)]
        no_nl = [t for t in with_writes if not t.evaluation_criteria.nl_assertions]
        leaked = set(telecom_leaked(module.get_tasks(None)) if domain == "telecom" else LEAKED[domain])
        final = [t for t in no_nl if t.id not in leaked]
        basis = Counter("+".join(r.value for r in t.evaluation_criteria.reward_basis or []) for t in final)
        rows.append((domain, len(train), len(with_writes), len(no_nl), len(final), len(no_nl) - len(final), dict(basis)))
    print("domain   train  writes  no_NL  after_leak=eligible  (removed)  reward_basis of eligible")
    for d, a, b, c, e, r, basis in rows:
        print(f"{d:<8} {a:>5} {b:>7} {c:>6} {e:>20} {r:>10}  {basis}")


if __name__ == "__main__":
    main()
