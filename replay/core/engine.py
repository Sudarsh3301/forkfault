"""Turn an Env, a Grader, a policy and per-step repair plans into label.py's rollout.

policy(messages, temperature, seed) -> assistant message.
fixes maps a step index to the repair plan (text) written for that step.
The trace must come from env.trace(), which carries the run to fork from.
"""
from tau2.data_model.message import SystemMessage

PLACEBO_PLAN = "Plan: keep a polite, professional tone and keep your sentences short."
RETRIES = 3


def _action(message_or_step):
    """What an assistant turn does, ignoring ids and timestamps."""
    calls = getattr(message_or_step, "tool_calls", None) or []
    calls = [c if isinstance(c, dict) else c.model_dump() for c in calls]
    if calls:
        return [(c["name"], c["arguments"]) for c in calls]
    return (message_or_step.content or "").strip()


def make_rollout(env, grader, policy, fixes):
    def rollout(trace, step, arm, seed, plan_step=None):
        plan = None
        if arm == "plan":
            plan = fixes[step]
        elif arm == "placebo":
            plan = PLACEBO_PLAN
        elif arm == "wrong_step":
            plan = fixes[plan_step]
            assert step != plan_step and step in env.forkable_steps(trace), (
                f"wrong_step needs a forkable step other than {plan_step}, got {step}")
        elif arm not in ("null", "resample"):
            raise ValueError(f"unknown arm: {arm}")

        fork = env.fork(trace.handle, step, seed=seed)
        try:
            first = True
            while not env.done(fork):
                messages = env.messages(fork)
                if plan is not None:
                    messages.insert(step, SystemMessage(role="system", content=plan))
                if first and arm == "resample":
                    real = _action(trace.steps[step])
                    # ponytail: if every try repeats the real action, the last one is used
                    for attempt in range(RETRIES + 1):
                        action = policy(messages, 0.7, seed + 1000 * attempt)
                        if _action(action) != real:
                            break
                else:
                    action = policy(messages, 0.0, seed)
                first = False
                env.step(fork, action)
            return grader.grade(fork, trace).passed
        finally:
            env.close(fork)

    return rollout
