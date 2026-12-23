"""Grade each task's gold actions (must pass) and a no-action run (must fail). No LLM call.

    local/tau2-env/Scripts/python -m replay.checks.check_gold_grade

Takes 10 eligible train tasks each from telecom and retail, evenly spaced.
Eligible: has a gold WRITE action, no NL assertions, not tagger-leaked (see count_eligible).
Telecom gold runs are made twice to see that the grade does not depend on random ids.
"""
import importlib
import sys

from loguru import logger

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.environment.toolkit import ToolType
from tau2.utils.utils import get_now

from replay.adapters.tau2_env import Tau2Env, Tau2Grader
from replay.checks.count_eligible import LEAKED, telecom_leaked

logger.remove()


def eligible(domain, n=10):
    module = importlib.import_module(f"tau2.domains.{domain}.environment")
    env = module.get_environment()
    kits = [k for k in (env.tools, getattr(env, "user_tools", None)) if k is not None]
    leaked = set(telecom_leaked(module.get_tasks(None)) if domain == "telecom" else LEAKED[domain])
    tasks = [
        t for t in module.get_tasks("train")
        if t.id not in leaked
        and t.evaluation_criteria
        and not t.evaluation_criteria.nl_assertions
        and any(k.has_tool(a.name) and k.tool_type(a.name) == ToolType.WRITE
                for a in t.evaluation_criteria.actions or [] for k in kits)
    ]
    picked = tasks[:: len(tasks) // n][:n]
    if domain == "telecom":
        # refuel_data is the gold action that can create a bill with a random id
        refuel = [t for t in tasks if any(a.name == "refuel_data" for a in t.evaluation_criteria.actions)]
        print(f"telecom eligible {len(tasks)}, with refuel_data {len(refuel)}")
        if refuel:
            picked = picked[:n - len(refuel[:3])] + refuel[:: max(1, len(refuel) // 3)][:3]
    return picked


class Script:
    """Gold actions in order, shared by the scripted agent and user."""

    def __init__(self, actions):
        self.todo = list(actions)

    def turn(self, role, cls, idle):
        if self.todo and self.todo[0].requestor == role:
            a = self.todo.pop(0)
            call = ToolCall(id=a.action_id, name=a.name, arguments=a.arguments, requestor=role)
            return cls(role=role, tool_calls=[call])
        return cls(role=role, content=idle)


class ScriptedUser:
    def __init__(self, script):
        self.script = script

    def get_init_state(self, message_history=None):
        return None

    def generate_next_message(self, message, state):
        msg = self.script.turn("user", UserMessage, "Go on." if self.script.todo else "###STOP###")
        msg.timestamp = get_now()
        return msg, state

    def set_seed(self, seed):
        pass

    def stop(self, message=None, state=None):
        pass


def run(domain, task, actions):
    script = Script(actions)
    env = Tau2Env(lambda t, s: ScriptedUser(script), domain=domain)
    h = env.reset(task, seed=0)
    told = " ".join(map(str, task.evaluation_criteria.communicate_info or [])) if actions else ""
    while not env.done(h):
        env.step(h, script.turn("assistant", AssistantMessage, f"Done. {told}"))
    errors = [m.content for m in h.orch.trajectory if getattr(m, "error", False)]
    assert not script.todo, f"{len(script.todo)} gold actions never ran"
    return env, h, errors


def grade(domain, task, actions):
    """(passed, reason, tool errors); an exception counts as neither pass nor fail."""
    try:
        env, h, errors = run(domain, task, actions)
        try:
            verdict = Tau2Grader(domain).grade(h, env.trace(h))
            return verdict.passed, verdict.reason, errors
        finally:
            env.close(h)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"[:600], []


def main():
    mark = {True: "pass", False: "fail", None: "ERROR"}
    bad = []
    print("grader:", Tau2Grader.version)
    for domain in ["telecom", "retail"]:
        for task in eligible(domain):
            gold = task.evaluation_criteria.actions
            basis = "+".join(b.value for b in task.evaluation_criteria.reward_basis)
            first = grade(domain, task, gold)
            again = grade(domain, task, gold) if domain == "telecom" else None
            empty = grade(domain, task, [])
            same = "-" if again is None else str(again[0] == first[0])
            refuel = any(a.name == "refuel_data" for a in gold)
            print(f"{domain:<8} {task.id[:70]:<70} {basis:<20} gold={mark[first[0]]} again_same={same} "
                  f"empty={mark[empty[0]]} acts={len(gold)} refuel={refuel} tool_errors={len(first[2])}")
            if first[0] is not True or empty[0] is not False or same == "False":
                bad.append((domain, task.id, first, empty))
    for domain, tid, first, empty in bad:
        print(f"\n{domain} {tid}\n  gold : {first[1]}\n  errors: {first[2][:3]}\n  empty: {empty[1]}")
    print(f"\n{len(bad)} of 20 tasks unexpected")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
