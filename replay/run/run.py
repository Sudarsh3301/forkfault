"""Baseline runs, then optionally fork-and-grade or label the failures.

    local/tau2-env/Scripts/python -m replay.run.run --model qwen2.5:1.5b --num-tasks 2
    ... --fork-arms null,plan     replay one step of the first failure (or first run) once per arm
    ... --label                   label_trace on every failed run

Endpoint: --base-url/--model/--api-key or REPLAY_BASE_URL/_MODEL/_API_KEY; the user
simulator takes --user-* or REPLAY_USER_*, falling back to the policy's.
Writes baselines.jsonl, rollouts.jsonl and labels.jsonl (appended) under --out.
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
from replay.labels.label import label_trace
from replay.run.llm import make_policy, make_user_factory
from replay.run.plans import make_fixes


BUDGET_MARGIN = 10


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
                "task": h.task.id, "seed": h.seed, "step": h.start, **getattr(h, "info", {}),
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
    p.add_argument("--fork-arms", help="comma list of null,plan,placebo,resample")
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
                for r in rows if wanted is None or r["task"] in wanted]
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
            rollout = make_rollout(env, grader, policy, fixes)
            print(f"fork at step {step} of {len(trace.steps)}: {fixes[step]}")
            for arm in a.fork_arms.split(","):
                t0 = time.perf_counter()
                passed = rollout(trace, step, arm, 0)
                print(f"arm {arm}: passed={passed} {time.perf_counter() - t0:.0f}s", flush=True)

    if a.label:
        def label(run):
            task, h, _ = run
            trace = env.trace(h)
            cands, fixes = candidates_and_fixes(env, task, trace, a.candidates, a.horizon)
            t0 = time.perf_counter()
            try:
                result = label_trace(trace, cands, len(trace.steps),
                                     make_rollout(env, grader, policy, fixes), k=a.k,
                                     forkable_steps=env.forkable_steps(trace))
            except Exception as e:
                logger.exception(f"labelling failed: {task.id} seed {h.seed}")
                result = {"error": repr(e)}
            row = {"task": task.id, "seed": h.seed, "candidates": cands, "fixes": fixes,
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
