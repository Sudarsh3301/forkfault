"""Build kaggle/calibration.ipynb (python kaggle/make_calibration.py).

The setup, clone/install and vLLM serve cells are read from make_notebook.py (parsed, not imported,
so that fidelity.ipynb is not rewritten)."""

import ast
import json
from pathlib import Path

HERE = Path(__file__).parent
BASE = next(ast.literal_eval(n.value) for n in ast.parse((HERE / "make_notebook.py").read_text("utf-8-sig")).body
            if isinstance(n, ast.Assign) and n.targets[0].id == "CELLS")


def base(marker):
    found = [src for kind, src in BASE if kind == "code" and marker in src]
    assert len(found) == 1, f"make_notebook.py: {len(found)} code cells contain {marker!r}"
    return ("code", found[0])


CELLS = [
("md", """# Calibration run: which domain and policy for claim 1, 2x T4, under 3 hours

Needs: accelerator GPU T4 x2 and internet on; code from the private dataset `replay-qa` (or a `GH_TOKEN` secret).
Stages: A smoke, B baselines (10 retail train tasks x 2 runs), C null-resume check on the failures,
optional second policy, summary. No labelling."""),
base("UserSecretsClient"),
base("git clone"),
base("VLLM_VERSION}"),
base("def serve("),
("code", """import collections, statistics
T0 = time.time()
RUN_SECONDARY = False
SECONDARY_DEADLINE_MIN = 90   # start the second policy only if the primary stages finished within this
DOMAINS = ["retail"]
ELIG = json.load(open(W / "replay-qa/data/eligible_tasks.json"))
TASKS = {d: ELIG[d][:10] for d in DOMAINS}   # 10 first: extend only if pass rate and timing look right
MAX_STEPS = 100   # a looping conversation stops here instead of holding a worker for 200 steps
for d in DOMAINS:
    print(d, len(ELIG[d]), "eligible; using", len(TASKS[d]))

def elapsed(stage):
    print(f"== {stage} done, {(time.time() - T0) / 60:.1f} min since the servers came up")

def run(tag, domain, policy, tasks, runs, extra=()):
    cmd = ["python", "-m", "replay.run.run", "--domain", domain, "--split", "train",
           *(["--tasks", *tasks] if tasks else []),
           "--runs", str(runs), "--workers", "8", "--model", policy, "--base-url", "http://localhost:8000/v1",
           "--api-key", "x", "--user-model", USER_SIM, "--user-base-url", USER_URL,
           "--user-api-key", "x", "--user-temperature", "0.7", "--max-steps", str(MAX_STEPS),
           "--out", str(OUT / tag), *extra]
    t = time.time()
    # stream: each run's result line reaches the Kaggle log as it happens, so a stall shows in minutes
    p = subprocess.Popen(cmd, cwd=W / "replay-qa", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = collections.deque(maxlen=40)
    with open(OUT / f"{tag}.log", "w") as f:
        for line in p.stdout:
            f.write(line); tail.append(line)
            if line.startswith(("baseline ", "nullcheck ", "label ", "localise ")) or "baselines in" in line \\
                    or "Error" in line or "Traceback" in line:
                print(f"[{(time.time()-t)/60:5.1f} min] {line.rstrip()[:300]}", flush=True)
    rc = p.wait()
    print(tag, "exit", rc, f"{time.time()-t:.0f}s", flush=True)
    if rc != 0:
        print("".join(tail))
        raise RuntimeError(f"stage {tag} failed; see {OUT}/{tag}.log")

def rows(tag, name="baselines.jsonl"):
    p = OUT / tag / name
    return [json.loads(l) for l in open(p)] if p.exists() else []

def baselines(tag, domain, policy):
    run(tag, domain, policy, TASKS[domain], 2)
    rs = rows(tag)
    errors = [r for r in rs if "error" in r]
    print(tag, "runs", len(rs), "errors", len(errors), errors[:1])
    if len(errors) * 2 >= len(rs):   # run.py exits 0 even when single runs crash
        raise RuntimeError(f"stage {tag}: {len(errors)} of {len(rs)} runs errored; see {OUT}/{tag}.log")"""),
("md", """## A. Smoke: one retail task, one run
Stop rule: no assistant tool calls means a parser or template problem. Fix that first."""),
("code", """run("A_smoke", "retail", POLICIES[0], TASKS["retail"][:1], 1)
r = rows("A_smoke")[0]
if "error" in r:
    raise RuntimeError(f"smoke run errored: {r['error']}")
print({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
agent_calls = sum(len(m.get("tool_calls") or []) for m in r["trajectory"] if m.get("role") == "assistant")
print("assistant tool calls:", agent_calls, "| messages:", len(r["trajectory"]))
if agent_calls == 0:
    raise RuntimeError("the policy made no tool calls: check the vLLM tool parser and chat template before going on")
elapsed("stage A")"""),
("md", """## B. Baselines, primary policy: 10 retail tasks x 2 runs"""),
("code", """for d in DOMAINS:
    baselines(f"B_{d}", d, POLICIES[0])
    elapsed(f"stage B {d}")"""),
("md", """## C. Null-resume check on stage B's failures (noise floor)"""),
("code", """for d in DOMAINS:
    failed = [r for r in rows(f"B_{d}") if "error" not in r and not r["passed"]]
    print(d, len(failed), "failures")
    if not failed:
        continue
    saved = OUT / f"C_{d}_input.jsonl"
    saved.write_text("".join(json.dumps(r) + "\\n" for r in failed))
    run(f"C_{d}", d, POLICIES[0], None, 1, extra=["--from-baselines", str(saved), "--null-check"])
    if not any("passed" in r for r in rows(f"C_{d}", "nullcheck.jsonl")):
        raise RuntimeError(f"stage C_{d} wrote no null-check verdicts; see {OUT}/C_{d}.log")
    elapsed(f"stage C {d}")"""),
("md", """## Optional: second policy, same baselines (pass rate and stability only)"""),
("code", """if RUN_SECONDARY and (time.time() - T0) / 60 < SECONDARY_DEADLINE_MIN:
    serve(POLICIES[1])
    for d in DOMAINS:
        baselines(f"S_{d}", d, POLICIES[1])
        elapsed(f"secondary {d}")
else:
    print("secondary policy skipped")"""),
("md", """## Summary
Stop rules: pass rate below 10% or above 80% -> different policy; null flip rate above 25% -> user sim too noisy
(lower temperature or a larger user sim); otherwise the domain with more failures, then the lower null flip rate."""),
("code", """def med(rs, key):
    v = [r[key] for r in rs if key in r]
    return statistics.median(v) if v else None

def stats(tag):
    rs = [r for r in rows(tag) if "error" not in r]
    by = collections.defaultdict(set)
    for r in rs: by[r["task"]].add(bool(r["passed"]))
    return {"runs": len(rs), "errors": len(rows(tag)) - len(rs),
            "pass_rate": sum(bool(r["passed"]) for r in rs) / len(rs),
            "failures": sum(not r["passed"] for r in rs),
            "mixed_tasks": sum(len(v) == 2 for v in by.values()),
            "median_seconds": med(rs, "seconds"),
            "median_policy_prompt_tokens": med(rs, "policy_prompt_tokens"),
            "median_user_prompt_tokens": med(rs, "user_prompt_tokens")}

SUMMARY, usable = {}, []
for d in DOMAINS:
    s = stats(f"B_{d}")
    null = [bool(r["passed"]) for r in rows(f"C_{d}", "nullcheck.jsonl") if "passed" in r]
    s["null_checks"] = len(null)
    s["null_flip_rate"] = sum(null) / len(null) if null else None
    SUMMARY[f"primary {d}"] = s
    if not 0.10 <= s["pass_rate"] <= 0.80:
        print(d, f"STOP: pass rate {s['pass_rate']:.0%} outside 10-80% -> different policy")
    elif s["null_flip_rate"] > 0.25:
        print(d, f"STOP: null flip rate {s['null_flip_rate']:.0%} above 25% -> user sim too noisy")
    else:
        usable.append((-s["failures"], s["null_flip_rate"], d))
    if rows(f"S_{d}"):
        SUMMARY[f"secondary {d}"] = stats(f"S_{d}")
for k, s in SUMMARY.items():
    print(k, json.dumps(s, indent=1))
(OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
if usable:
    print("RECOMMENDATION: domain", min(usable)[2], "with", POLICIES[0])
else:
    print("RECOMMENDATION: neither domain passes the stop rules with the primary policy")
elapsed("summary")"""),
("code", """%%bash
cd /kaggle/working && tar czf out.tgz out && ls -la out.tgz"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown" if k == "md" else "code", "metadata": {}, "source": src,
                 **({} if k == "md" else {"outputs": [], "execution_count": None})} for k, src in CELLS]}
(HERE / "calibration.ipynb").write_text(json.dumps(nb, indent=1))
print("cells", len(CELLS))
