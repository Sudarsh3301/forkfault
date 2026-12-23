"""Write the eligible task ids per domain (same filter as count_eligible) to a JSON file.

    local/tau2-env/Scripts/python -m replay.checks.dump_eligible out.json
"""

import importlib
import json
import sys

from tau2.environment.toolkit import ToolType

from replay.checks.count_eligible import LEAKED, telecom_leaked


def eligible(domain):
    module = importlib.import_module(f"tau2.domains.{domain}.environment")
    env = module.get_environment()
    kits = [k for k in (env.tools, getattr(env, "user_tools", None)) if k is not None]

    def writes(task):
        criteria = task.evaluation_criteria
        return any(
            k.has_tool(a.name) and k.tool_type(a.name) == ToolType.WRITE
            for a in (criteria.actions or [] if criteria else [])
            for k in kits
        )

    leaked = set(telecom_leaked(module.get_tasks(None)) if domain == "telecom" else LEAKED[domain])
    return [t.id for t in module.get_tasks("train")
            if writes(t) and not t.evaluation_criteria.nl_assertions and t.id not in leaked]


if __name__ == "__main__":
    out = {d: eligible(d) for d in ("telecom", "retail")}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print({d: len(v) for d, v in out.items()})
