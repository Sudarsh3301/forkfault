"""Repair plans written from a task's gold actions.

A plan at step t names the next gold action(s) not yet performed before t, so a
label means "fixable with an oracle hint". The placebo plan is engine.PLACEBO_PLAN.
"""
import json


def _norm(v):
    """Lists of plain values compare as sets: ["b", "a"] and ["a", "b"] are the same argument."""
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        v = [_norm(x) for x in v]
        return sorted(v, key=json.dumps) if all(not isinstance(x, (dict, list)) for x in v) else v
    return v


def _key(requestor, name, arguments):
    # 2.0 and 2 are the same argument, as they are to tau2's evaluator
    args = json.loads(json.dumps(arguments or {}), parse_float=lambda x: int(float(x)) if float(x).is_integer() else float(x))
    return requestor, name, json.dumps(_norm(args), sort_keys=True)


def remaining_actions(task, trace, step):
    criteria = task.evaluation_criteria
    done = [_key(s.role, c["name"], c["arguments"]) for s in trace.steps[:step] for c in s.tool_calls]
    left = []
    for action in (criteria.actions or []) if criteria else []:
        key = _key(action.requestor, action.name, action.arguments)
        if key in done:
            done.remove(key)
        else:
            left.append(action)
    return left


def next_action(task, trace, step):
    """The first gold action, in order, not matched before `step`; None if all are."""
    return next(iter(remaining_actions(task, trace, step)), None)


def next_write(task, trace, step, writes):
    """The first gold write call of the agent not yet made before `step`; None if all are.

    Reads are skipped: a gold lookup the agent did another way would otherwise stay
    "next" for the rest of the run, and a swap would inject a useless read.
    """
    left = [a for a in remaining_actions(task, trace, step) if a.requestor == "assistant" and a.name in writes]
    # the agent's own write at this step names which gold write it was attempting: a wrong cancel
    # is fixed by the gold cancel, not by whatever gold write happens to come first
    own = {c["name"] for c in trace.steps[step].tool_calls} if step < len(trace.steps) else set()
    return next((a for a in left if a.name in own), left[0] if left else None)


def make_swaps(task, trace, steps, writes=None):
    """The `swaps` dict engine.make_rollout expects.

    With `writes` (the domain's write tool names): the next gold write per step.
    Without: the next gold action, if it is the agent's.
    """
    if writes is not None:
        nexts = {step: next_write(task, trace, step, writes) for step in steps}
        return {step: a for step, a in nexts.items() if a is not None}
    nexts = {step: next_action(task, trace, step) for step in steps}
    return {step: a for step, a in nexts.items() if a is not None and a.requestor == "assistant"}


def wrong_write_steps(task, trace, writes):
    """Agent steps that make a write call no gold action matches."""
    criteria = task.evaluation_criteria
    gold = {_key(a.requestor, a.name, a.arguments) for a in (criteria.actions or [])} if criteria else set()
    return [i for i, s in enumerate(trace.steps) if s.role == "assistant"
            and any(c["name"] in writes and _key("assistant", c["name"], c["arguments"]) not in gold
                    for c in s.tool_calls)]


def swap_candidates(task, trace, usable, writes, n):
    """The last n usable steps with a gold write still to make, plus every wrong write among them."""
    swappable = [s for s in usable if next_write(task, trace, s, writes) is not None]
    wrong = set(wrong_write_steps(task, trace, writes)) & set(swappable)
    return sorted(set(swappable[-n:]) | wrong)


def action_text(action):
    args = json.dumps(action.arguments) if action.arguments else "no arguments"
    if action.requestor == "user":
        return (f"ask the user to {action.name.replace('_', ' ')} "
                f"(their tool {action.name} with {args})")
    return f"call {action.name} with {args}"


def make_fixes(task, trace, steps, horizon=1):
    """The `fixes` dict engine.make_rollout expects. Steps with nothing left to do get no plan."""
    fixes = {}
    for step in steps:
        left = remaining_actions(task, trace, step)[:horizon]
        if left:
            fixes[step] = "At this point, " + ", then ".join(map(action_text, left)) + "."
    return fixes
