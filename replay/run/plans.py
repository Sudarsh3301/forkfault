"""Repair plans written from a task's gold actions.

A plan at step t names the next gold action(s) not yet performed before t, so a
label means "fixable with an oracle hint". The placebo plan is engine.PLACEBO_PLAN.
"""
import json


def _key(requestor, name, arguments):
    # 2.0 and 2 are the same argument, as they are to tau2's evaluator
    args = json.loads(json.dumps(arguments or {}), parse_float=lambda x: int(float(x)) if float(x).is_integer() else float(x))
    return requestor, name, json.dumps(args, sort_keys=True)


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


def make_swaps(task, trace, steps):
    """The `swaps` dict engine.make_rollout expects: steps whose next gold action is the agent's."""
    nexts = {step: next_action(task, trace, step) for step in steps}
    return {step: a for step, a in nexts.items() if a is not None and a.requestor == "assistant"}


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
