"""Baseline runs, then optionally fork-and-grade or label the failures.

    local/tau2-env/Scripts/python -m replay.run.run --model qwen2.5:1.5b --num-tasks 2
    ... --fork-arms null,plan     replay one step of the first failure (or first run) once per arm
    ... --label                   label_trace on every failed run
    ... --localise                the fix at one step and about 3 steps either side, every failed run
    ... --null-check              resume failed runs unchanged, to measure how often the outcome flips

Endpoint: --base-url/--model/--api-key or REPLAY_BASE_URL/_MODEL/_API_KEY; the user
simulator takes --user-* or REPLAY_USER_*, falling back to the policy's.
Writes baselines.jsonl, rollouts.jsonl, labels.jsonl, localise.jsonl and
nullcheck.jsonl (appended) under --out.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from loguru import logger
from tau2.registry import registry

from replay.adapters.tau2_env import Tau2Env, Tau2Grader
from replay.core.engine import make_rollout
from replay.labels.label import SWAP_ARMS, label_trace
from replay.run.llm import make_policy, make_user_factory
from replay.run.plans import make_fixes, make_swaps, next_action, swap_candidates


BUDGET_MARGIN = 10
INNER_WORKERS = 4   # parallel rollouts within one run's sweep or labelling, on top of --workers runs


class Log:
    def __init__(self, out):
        self.out, self.lock = Path(out), threading.Lock()
        self.out.mkdir(parents=True, exist_ok=True)

    def __call__(self, name, row):
        with self.lock, open(self.out / f"{name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def tokens(messages):
    """Token counts by speaker. Discarded generations (retries, resample tries) are not counted."""
    out = {}
    for m in messages:
        for key, n in (getattr(m, "usage", None) or {}).items():
            name = f"{'policy' if m.role == 'assistant' else 'user'}_{key}"
            out[name] = out.get(name, 0) + n
    return out


def dump(messages):
    return [m.model_dump(mode="json", exclude={"raw_data"}) for m in messages]


class LoggedEnv(Tau2Env):
    """Logs seconds and tokens of each fork when it is closed."""

    def __init__(self, log, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = log

    def fork(self, h, step, seed=None):
        started = time.perf_counter()
        fork = super().fork(h, step, seed=seed)
        fork.start, fork.started = step, started
        return fork

    def close(self, h):
        if h.orch is not None and hasattr(h, "start"):
            new = h.orch.trajectory[h.start:]
            self.log("rollouts", {
                "task": h.task.id, "seed": h.seed, "step": h.start, "arm": getattr(h, "arm", None),
                **getattr(h, "info", {}),
                "seconds": round(time.perf_counter() - h.started, 1), **tokens(new),
                "trajectory": dump(new)})
        super().close(h)


class LoggedGrader(Tau2Grader):
    def grade(self, h, trace):
        verdict = super().grade(h, trace)
        h.info = {"passed": verdict.passed, "reason": verdict.reason}
        return verdict


def baseline(env, grader, policy, log, task, seed):
    started = time.perf_counter()
    h = None
    try:
        h = env.reset(task, seed)
        while not env.done(h):
            env.step(h, policy(env.messages(h), 0.0, seed))
        verdict = grader.grade(h, env.trace(h))
    except Exception as e:  # one broken run must not lose the others
        logger.exception(f"baseline failed: {task.id} seed {seed}")
        log("baselines", {"task": task.id, "seed": seed, "error": repr(e)})
        if h is not None:
            env.close(h)
        return None
    row = {"task": task.id, "seed": seed, "passed": verdict.passed, "reason": verdict.reason,
           "seconds": round(time.perf_counter() - started, 1), **tokens(h.orch.trajectory)}
    log("baselines", {**row, "trajectory": dump(h.orch.trajectory)})
    print("baseline", json.dumps(row), flush=True)
    return task, h, verdict.passed


def candidates_and_fixes(env, task, trace, n, horizon):
    """The last n forkable steps that still have a gold action to hint at.

    A fork keeps the step count already used, so steps within BUDGET_MARGIN of
    max_steps are skipped: a replay from there ends before a fix can show.
    """
    forkable = env.forkable_steps(trace)
    fixes = make_fixes(task, trace, forkable, horizon)
    return sorted(s for s in fixes if s <= env.max_steps - BUDGET_MARGIN)[-n:], fixes


def usable_steps(env, trace):
    return [s for s in env.forkable_steps(trace) if s <= env.max_steps - BUDGET_MARGIN]


def localise(env, grader, policy, log, run, n_candidates, k):
    """The fix written for step t, tried at t and at the forkable steps nearest t-3 and t+3.

    The fix stays the one for t at every position; only the position changes.
    """
    task, h, _ = run
    trace = env.trace(h)
    cands, fixes = candidates_and_fixes(env, task, trace, n_candidates, 1)
    if not cands:
        print("localise", task.id, h.seed, "no forkable step with a plan", flush=True)
        return
    t = cands[0]
    positions = {0: t}
    for offset in (-3, 3):
        target = t + offset
        if 0 <= target < len(trace.steps):
            s = min(usable_steps(env, trace), key=lambda s: (abs(s - target), -abs(s - t)))
            if (s - t) * offset > 0:
                positions[offset] = s
    gold = next_action(task, trace, t)
    arm = "swap" if gold.requestor == "assistant" else "plan"
    rollout = make_rollout(env, grader, policy, {p: fixes[t] for p in positions.values()},
                           swaps={p: gold for p in positions.values()})
    for position, step, this_arm in [*((o, s, arm) for o, s in sorted(positions.items())), ("null", t, "null")]:
        passed = sum(rollout(trace, step, this_arm, seed) for seed in range(1, k + 1))
        row = {"task": task.id, "seed": h.seed, "t": t, "position": position, "step": step,
               "arm": this_arm, "fix": fixes[t], "passed": passed, "k": k}
        log("localise", row)
        print("localise", json.dumps(row), flush=True)


def null_check(env, grader, policy, log, run, name="nullcheck"):
    """Resumes a run unchanged from about 1/3 and 2/3 of its trace, with a new seed.

    On failed runs it measures noise (flips to pass); on passed runs ("poscheck") it is the
    positive control: a working resume should mostly pass again.
    """
    task, h, _ = run
    trace = env.trace(h)
    usable = usable_steps(env, trace)
    rollout = make_rollout(env, grader, policy, {})
    for step in sorted({min(usable, key=lambda s: abs(s - len(trace.steps) * i / 3)) for i in (1, 2)} if usable else ()):
        row = {"task": task.id, "seed": h.seed, "resume_seed": h.seed + 1000, "step": step,
               "passed": rollout(trace, step, "null", h.seed + 1000)}
        log(name, row)
        print(name, json.dumps(row), flush=True)


def sweep(env, grader, policy, log, run, n_steps, k, at=None, seed_offset=0):
    """Pass rate of k policy samples at temperature 0.7, resumed from agent steps of a run.

    The steps are `at` (explicit, for a bisection) or n evenly spaced usable steps. Needs no gold
    actions. seed_offset gives fresh seeds, so a confirmation does not reuse the sample that found a drop.
    """
    task, h, _ = run
    trace = env.trace(h)
    usable = usable_steps(env, trace)
    if at is not None:
        bad = [s for s in at if s not in usable]
        assert not bad, f"{task.id}/{h.seed}: steps {bad} are not usable agent steps {usable}"
        picks = sorted(set(at))
    else:
        picks = sorted({usable[round(i * (len(usable) - 1) / max(n_steps - 1, 1))] for i in range(n_steps)}) if usable else []
    rollout = make_rollout(env, grader, policy, {})
    seeds = range(1 + seed_offset, k + 1 + seed_offset)
    with ThreadPoolExecutor(INNER_WORKERS) as pool:
        for step in picks:
            passed = sum(map(bool, pool.map(lambda seed: rollout(trace, step, "explore", seed), seeds)))
            row = {"task": task.id, "seed": h.seed, "step": step, "passed": passed, "k": k, "seed_offset": seed_offset}
            log("sweep", row)
            print("sweep", json.dumps(row), flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="telecom")
    p.add_argument("--split", default="train")
    p.add_argument("--tasks", nargs="*", help="task ids; default: the first --num-tasks of the split")
    p.add_argument("--num-tasks", type=int, default=2)
    p.add_argument("--runs", type=int, default=1, help="baseline runs per task, seeds 0..runs-1")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--out", default=str(Path(__file__).parent / "out"))
    for flag in ("model", "base-url", "api-key", "user-model", "user-base-url", "user-api-key"):
        p.add_argument(f"--{flag}")
    p.add_argument("--user-temperature", type=float, default=0.7)
    p.add_argument("--extra", type=json.loads, default={},
                   help="JSON of extra completion arguments for both, e.g. vLLM extra_body")
    p.add_argument("--plan-role", choices=("system", "user"), default="system",
                   help="use user with Ollama, which moves mid-history system messages to the top")
    p.add_argument("--label", action="store_true")
    p.add_argument("--from-baselines", help="baselines.jsonl of an earlier session: fork and label those runs "
                                            "instead of generating new ones (--tasks filters it)")
    p.add_argument("--fork-arms", help="comma list of null,plan,placebo,resample,swap")
    p.add_argument("--localise", action="store_true",
                   help="on every failed run, try one step's fix at that step and about 3 steps either side")
    p.add_argument("--null-check", action="store_true",
                   help="resume every failed run unchanged from two steps, to measure outcome flips")
    p.add_argument("--positive-check", action="store_true",
                   help="resume every PASSED run unchanged from two steps: a working resume mostly passes")
    p.add_argument("--sweep", type=int, default=0, metavar="N",
                   help="on every failed run, k policy samples at temperature 0.7 from N spaced agent steps")
    p.add_argument("--sweep-at", type=json.loads, default=None,
                   help='JSON {"task/seed": [steps]}: sweep exactly these steps (runs not listed are skipped)')
    p.add_argument("--seed-offset", type=int, default=0, help="sweep seeds start at 1 + this, for fresh samples")
    p.add_argument("--label-rule", choices=("earliest", "latest"), default="earliest",
                   help="which confirmed step becomes the label")
    p.add_argument("--label-arm", choices=("plan", "swap"), default="plan",
                   help="swap: put the next gold write call at the step, against null only "
                        "(candidates: last --candidates steps with a gold write left, plus wrong writes)")
    p.add_argument("--candidates", type=int, default=4)
    p.add_argument("--horizon", type=int, default=1, help="gold actions named per plan")
    p.add_argument("-k", type=int, default=4)
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    log = Log(a.out)
    tasks = registry.get_tasks_loader(a.domain)(None if a.tasks else a.split)
    if a.tasks:
        by_id = {t.id: t for t in tasks}
        tasks = [by_id[i] for i in a.tasks]
    else:
        tasks = tasks[:a.num_tasks]

    policy = make_policy(a.domain, a.model, a.base_url, a.api_key, extra=a.extra,
                         plan_role=a.plan_role)
    user = make_user_factory(a.domain, a.user_model or a.model, a.user_base_url or a.base_url,
                             a.user_api_key or a.api_key, a.user_temperature, extra=a.extra)
    env = LoggedEnv(log, user, domain=a.domain, max_steps=a.max_steps)
    grader = LoggedGrader(a.domain)

    started = time.perf_counter()
    if a.from_baselines:   # saved runs from an earlier session: no new baselines
        wanted = {t.id for t in tasks} if a.tasks else None
        by_id = {t.id: t for t in registry.get_tasks_loader(a.domain)(None)}
        rows = [json.loads(l) for l in open(a.from_baselines, encoding="utf8")]
        runs = [(by_id[r["task"]], env.from_messages(by_id[r["task"]], r["trajectory"], r["seed"]), r["passed"])
                for r in rows if "trajectory" in r and (wanted is None or r["task"] in wanted)]
        print(f"{len(runs)} saved baselines from {a.from_baselines}, {sum(r[2] for r in runs)} passed", flush=True)
    else:
        with ThreadPoolExecutor(a.workers) as pool:
            jobs = [pool.submit(baseline, env, grader, policy, log, t, s)
                    for t in tasks for s in range(a.runs)]
            runs = [r for r in (j.result() for j in jobs) if r]
        print(f"{len(runs)}/{len(jobs)} baselines in {time.perf_counter() - started:.0f}s, "
              f"{sum(r[2] for r in runs)} passed", flush=True)
    failures = [r for r in runs if not r[2]]

    if a.fork_arms and runs:
        task, h, _ = (failures or runs)[0]
        trace = env.trace(h)
        cands, fixes = candidates_and_fixes(env, task, trace, a.candidates, a.horizon)
        if not cands:
            print("no forkable step with a plan")
        else:
            step = cands[-1]
            rollout = make_rollout(env, grader, policy, fixes, make_swaps(task, trace, [step]))
            print(f"fork at step {step} of {len(trace.steps)}: {fixes[step]}")
            for arm in a.fork_arms.split(","):
                t0 = time.perf_counter()
                passed = rollout(trace, step, arm, 0)
                outcome = "not applicable" if passed is None else f"passed={passed}"
                print(f"arm {arm}: {outcome} {time.perf_counter() - t0:.0f}s", flush=True)

    def each_failure(name, work, which=None):
        def safe(run):
            try:
                work(run)
            except Exception as e:  # one broken run must not lose the others
                logger.exception(f"{name} failed: {run[0].id} seed {run[1].seed}")
                log(name, {"task": run[0].id, "seed": run[1].seed, "error": repr(e)})

        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(safe, failures if which is None else which))

    if a.positive_check:
        each_failure("poscheck", lambda r: null_check(env, grader, policy, log, r, "poscheck"),
                     [r for r in runs if r[2]])
    if a.null_check:
        each_failure("nullcheck", lambda r: null_check(env, grader, policy, log, r))
    if a.sweep_at:
        chosen = [r for r in failures if f"{r[0].id}/{r[1].seed}" in a.sweep_at]
        each_failure("sweep", lambda r: sweep(env, grader, policy, log, r, 0, a.k,
                                              at=a.sweep_at[f"{r[0].id}/{r[1].seed}"], seed_offset=a.seed_offset),
                     chosen)
    elif a.sweep:
        each_failure("sweep", lambda r: sweep(env, grader, policy, log, r, a.sweep, a.k, seed_offset=a.seed_offset))
    if a.localise:
        each_failure("localise", lambda r: localise(env, grader, policy, log, r, a.candidates, a.k))

    if a.label:
        def label(run):
            task, h, _ = run
            trace = env.trace(h)
            if a.label_arm == "swap":
                writes = env.write_tools()
                cands = swap_candidates(task, trace, usable_steps(env, trace), writes, a.candidates)
                swaps = make_swaps(task, trace, cands, writes)
                fixes = {s: f"swap {g.name} {json.dumps(g.arguments)}" for s, g in swaps.items()}
                rollout = make_rollout(env, grader, policy, {}, swaps)
                extra = {"arms": SWAP_ARMS, "fix": "swap"}
            else:
                cands, fixes = candidates_and_fixes(env, task, trace, a.candidates, a.horizon)
                rollout, extra = make_rollout(env, grader, policy, fixes), {}
            t0 = time.perf_counter()
            try:
                with ThreadPoolExecutor(INNER_WORKERS) as inner:
                    result = label_trace(trace, cands, len(trace.steps), rollout, k=a.k,
                                         forkable_steps=env.forkable_steps(trace), rule=a.label_rule,
                                         map_fn=inner.map, **extra)
            except Exception as e:
                logger.exception(f"labelling failed: {task.id} seed {h.seed}")
                result = {"error": repr(e)}
            row = {"task": task.id, "seed": h.seed, "candidates": cands, "fixes": fixes,
                   "rule": a.label_rule, "label_arm": a.label_arm,
                   "seconds": round(time.perf_counter() - t0, 1), **result}
            log("labels", row)
            print("label", task.id, h.seed, row.get("label"), row.get("reason"), row.get("error", ""),
                  f"{row['seconds']}s", flush=True)

        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(label, failures))

    for _, h, _ in runs:
        env.close(h)


if __name__ == "__main__":
    main()
