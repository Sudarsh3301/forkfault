"""Screen candidate steps with replays, confirm the best, and label the failure."""
import random
from typing import Protocol

SCREEN_ARMS = ("plan", "placebo", "wrong_step", "resample", "null")
SWAP_ARMS = ("swap", "null")


class Rollout(Protocol):
    def __call__(self, trace, step: int, arm: str, seed: int, **kw) -> bool:
        """Replay from `step` and say whether the task passed.

        For arm "wrong_step", `step` is where the plan is injected and the
        keyword `plan_step` is the step the plan was written for.
        """


def stable(outcomes):
    """Keep a task only if its three no-change runs agree."""
    if len(outcomes) != 3:
        raise ValueError("need exactly 3 no-change outcomes")
    return len(set(outcomes)) == 1


def _wrong_step(t, candidates, forkable_steps, min_gap=3):
    """A forkable step away from t and the candidates, later than t if possible; else None."""
    far = [s for s in forkable_steps if abs(s - t) >= min_gap and s not in candidates]
    pool = [s for s in far if s > t] or far
    return random.Random(t).choice(pool) if pool else None


NO_WRONG_STEP = "no forkable step at least 3 away from the plan step and outside the candidates"


def label_trace(trace, candidates, n_steps, rollout: Rollout,
                delta=0.5, max_null=0.25, k=4, n_confirm=2, forkable_steps=None, rule="earliest",
                arms=SCREEN_ARMS, fix="plan", map_fn=map):
    """rule picks the label among the confirmed steps: "earliest" or "latest".

    arms are the arms replayed at each candidate; fix is the one that must beat the
    controls (null and, if present, placebo) by delta. A step is confirmed only if its
    fix pass rate on k fresh seeds clears that margin and null stays at most max_null.
    No confirmed step means unattributed, not harmless: see the reason.
    """
    if rule not in ("earliest", "latest"):
        raise ValueError(f"unknown label rule: {rule}")
    if fix not in arms or "null" not in arms:
        raise ValueError(f"arms {arms} must include the fix arm {fix!r} and 'null'")
    controls = [a for a in ("null", "placebo") if a in arms]
    sign = 1 if rule == "earliest" else -1  # also breaks screening ties toward the wanted end
    used = 0
    if "wrong_step" in arms:
        if forkable_steps is None:
            steps = getattr(trace, "steps", None)
            if steps is None:
                raise ValueError("forkable_steps is required: the trace has no steps to read roles from")
            # step 0 is the opening message: there is no history to resume from
            forkable_steps = [i for i, s in enumerate(steps) if i > 0 and s.role == "assistant"]
        wrong = {t: _wrong_step(t, candidates, forkable_steps) for t in candidates}
    else:
        wrong = {t: None for t in candidates}

    def rates(t, seeds):
        nonlocal used
        out = {}
        for arm in arms:
            if arm == "wrong_step" and wrong[t] is None:
                out["p_wrong"] = None
                continue
            if arm == "wrong_step":
                passed = list(map_fn(lambda s: rollout(trace, wrong[t], arm, s, plan_step=t), seeds))
            else:
                passed = list(map_fn(lambda s: rollout(trace, t, arm, s), seeds))  # map_fn may run seeds in parallel
            used += len(passed)
            key = "p_wrong" if arm == "wrong_step" else "p_" + arm
            out[key] = sum(map(bool, passed)) / len(passed)  # None (not applicable) counts as a fail
        return out

    def margin(r):
        return r["p_" + fix] - max(r["p_" + c] for c in controls)

    screen = {t: rates(t, [0]) for t in candidates}
    best = sorted(candidates,
                  key=lambda t: (-margin(screen[t]), -screen[t]["p_" + fix], sign * t))[:n_confirm]
    # fresh seeds: the screening sample that selected a step is not counted again
    soft = {t: {**rates(t, range(1, k + 1)), "n_samples": k} for t in sorted(best)}
    if "wrong_step" in arms:
        for t in soft:
            soft[t].update(wrong_step=wrong[t], wrong_skipped=None if wrong[t] is not None else NO_WRONG_STEP)

    rescuing = [t for t, r in soft.items() if margin(r) >= delta and r["p_null"] <= max_null]
    reason = None
    if not rescuing:
        if not soft:
            reason = "no_candidates"
        elif any(r["p_null"] > max_null for r in soft.values()):
            reason = "null_too_high"
        elif "placebo" in arms and any(r["p_" + fix] >= delta and r["p_placebo"] >= r["p_" + fix]
                                       for r in soft.values()):
            reason = "placebo_matches_plan"
        else:
            reason = "no_fixable_step"
    result = {"label": rescuing[0 if sign == 1 else -1] if rescuing else None, "reason": reason,
              "rescuing": rescuing, "soft": soft, "rollouts": used, "fix_arm": fix}
    if "wrong_step" in arms:
        result["wrong_skipped"] = {t: NO_WRONG_STEP for t in sorted(candidates) if wrong[t] is None}
    return result
