"""Build kaggle/gate.ipynb (python kaggle/make_gate.py): gate, bisect and confirm the explore sweep.

V(t) = how often the agent at temperature 0.7 still wins the task when resumed before agent step t.
It measures recoverability, not cause. Gate: drop runs that are not recoverable from the start or show
no drop. Bisect: narrow each remaining drop to adjacent agent steps (at most 3 probes). Confirm: the
drop must hold on fresh seeds. The setup and server cells come from make_notebook.py.
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).parent
BASE = next(ast.literal_eval(n.value) for n in ast.parse((HERE / "make_notebook.py").read_text("utf-8-sig")).body
            if isinstance(n, ast.Assign) and n.targets[0].id == "CELLS")


def base(marker):
    found = [c for c in BASE if c[0] == "code" and marker in c[1]]
    assert len(found) == 1, f"make_notebook.py: {len(found)} code cells contain {marker!r}"
    return found[0]


CELLS = [
("md", """# Gate, bisect, confirm: where is a failed run lost? (retail, 2x T4)

Forks the 8 failed runs saved by calibration v4. V(t) = pass rate of the agent at temperature 0.7
resumed before agent step t (k=8). Steps after the agent's first text turn following its last tool
result are left out (goodbye chatter).
Stop rules: fewer than 3 runs survive the gate -> stop; a drop must be >= 0.5 and hold on fresh seeds."""),
base("UserSecretsClient"),
base("git clone"),
base("VLLM_VERSION}"),
base("def serve("),
("code", """import collections, time
T0 = time.time()
K, MIN_V0, MIN_DROP, MAX_PROBES, MAX_CONFIRM = 8, 3 / 8, 0.5, 3, 4
SAVED = {(r["task"], r["seed"]): r for r in map(json.loads, open(W / "replay-qa/data/v4_retail_baselines.jsonl"))}
RUNS = [("20", 0), ("20", 1), ("23", 0), ("23", 1), ("30", 0), ("30", 1), ("8", 1), ("15", 0)]
# write diff, for the comparison only (from the saved trajectories and gold actions)
DIFF = {("8", 1): "wrong write 28", ("20", 0): "wrong write 22", ("20", 1): "wrong write 36",
        ("15", 0): "errored write 12, omission", ("23", 0): "omission", ("23", 1): "omission",
        ("30", 0): "omission", ("30", 1): "omission"}
INPUT = OUT / "gate_input.jsonl"
INPUT.write_text("".join(json.dumps(SAVED[r]) + "\\n" for r in RUNS))

def steps(r):
    \"\"\"Usable agent steps, up to the agent's first text turn after its last tool result.\"\"\"
    t = r["trajectory"]
    agent = [i for i, m in enumerate(t) if i > 0 and m["role"] == "assistant" and i <= 90]
    last_tool = max((i for i, m in enumerate(t) if m["role"] == "tool"), default=0)
    end = next((i for i in agent if i > last_tool and not m_calls(t[i])), agent[-1])
    return [i for i in agent if i <= end]

def m_calls(m):
    return bool(m.get("tool_calls"))

STEPS = {r: steps(SAVED[r]) for r in RUNS}
for r in RUNS: print(r, "agent steps", STEPS[r], "|", DIFF[r])

def run(tag, at, offset=0):
    at = {f"{t}/{s}": sorted(set(v)) for (t, s), v in at.items() if v}
    cmd = ["python", "-m", "replay.run.run", "--domain", "retail", "--from-baselines", str(INPUT),
           "--workers", "8", "--model", POLICIES[0], "--base-url", "http://localhost:8000/v1",
           "--api-key", "x", "--user-model", USER_SIM, "--user-base-url", USER_URL,
           "--user-api-key", "x", "--user-temperature", "0.7", "--max-steps", "100",
           "--sweep-at", json.dumps(at), "-k", str(K), "--seed-offset", str(offset), "--out", str(OUT / tag)]
    t = time.time()
    p = subprocess.Popen(cmd, cwd=W / "replay-qa", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = collections.deque(maxlen=40)
    with open(OUT / f"{tag}.log", "w") as f:
        for line in p.stdout:
            f.write(line); tail.append(line)
            if line.startswith("sweep ") or "Error" in line or "Traceback" in line:
                print(f"[{(time.time()-t)/60:5.1f} min] {line.rstrip()[:300]}", flush=True)
    rc = p.wait()
    print(tag, "exit", rc, f"{time.time()-t:.0f}s", f"| {(time.time()-T0)/60:.1f} min since start", flush=True)
    if rc != 0:
        print("".join(tail))
        raise RuntimeError(f"stage {tag} failed; see {OUT}/{tag}.log")
    p = OUT / tag / "sweep.jsonl"
    rows = [json.loads(l) for l in open(p)] if p.exists() else []
    return {((r["task"], r["seed"]), r["step"]): r["passed"] / r["k"] for r in rows if "passed" in r}

V = {}   # (run, step) -> pass rate on seeds 1..K"""),
("md", """## 1. Gate: V at the first and last usable agent step of every run"""),
("code", """V.update(run("gate", {r: [STEPS[r][0], STEPS[r][-1]] for r in RUNS}))
STATE, VERDICT = {}, {}
for r in RUNS:
    lo, hi = 0, len(STEPS[r]) - 1
    v0, v1 = V.get((r, STEPS[r][lo])), V.get((r, STEPS[r][hi]))
    if v0 is None or v1 is None: VERDICT[r] = "missing"; continue
    if v0 < MIN_V0: VERDICT[r] = f"not recoverable from the start (V={v0:.2f})"
    elif v0 - v1 < MIN_DROP: VERDICT[r] = f"diffuse: no drop >= {MIN_DROP} (V {v0:.2f} -> {v1:.2f})"
    else: STATE[r] = [lo, hi]
    print(r, f"V(first)={v0:.2f} V(last)={v1:.2f}", VERDICT.get(r, "survives"))
print(len(STATE), "of", len(RUNS), "runs survive the gate")
if len(STATE) < 3:
    print("STOP RULE: fewer than 3 runs survive the gate: do not sweep further")"""),
("md", """## 2. Bisect each surviving drop to adjacent agent steps (at most 3 probes)"""),
("code", """for probe in range(MAX_PROBES if len(STATE) >= 3 else 0):
    mids = {r: (lo + hi) // 2 for r, (lo, hi) in STATE.items() if hi - lo > 1}
    if not mids: break
    V.update(run(f"bisect{probe + 1}", {r: [STEPS[r][m]] for r, m in mids.items()}))
    for r, m in mids.items():
        lo, hi = STATE[r]
        vlo, vm, vhi = (V[(r, STEPS[r][i])] for i in (lo, m, hi))
        STATE[r] = [m, hi] if vm >= (vlo + vhi) / 2 else [lo, m]   # the drop is on the side that changed more
        print(r, f"V({STEPS[r][lo]})={vlo:.2f} V({STEPS[r][m]})={vm:.2f} V({STEPS[r][hi]})={vhi:.2f} ->",
              [STEPS[r][i] for i in STATE[r]])"""),
("md", """## 3. Confirm the largest drops on 8 fresh seeds"""),
("code", """def drop(r):
    lo, hi = STATE[r]
    return V[(r, STEPS[r][lo])] - V[(r, STEPS[r][hi])]
cands = sorted((r for r in STATE if drop(r) >= MIN_DROP), key=drop, reverse=True)[:MAX_CONFIRM]
for r in STATE:
    if r not in cands:
        VERDICT[r] = (f"drop shrank to {drop(r):.2f} while bisecting" if drop(r) < MIN_DROP else
                      f"drop {drop(r):.2f} between steps {[STEPS[r][i] for i in STATE[r]]}, not confirmed "
                      f"(only the {MAX_CONFIRM} largest drops get fresh seeds)")
F = run("confirm", {r: [STEPS[r][i] for i in STATE[r]] for r in cands}, offset=100) if cands else {}
for r in cands:
    a, b = (STEPS[r][i] for i in STATE[r])
    fa, fb = F.get((r, a)), F.get((r, b))
    ok = fa is not None and fb is not None and fa - fb >= MIN_DROP
    VERDICT[r] = (f"CONFIRMED drop between agent steps {a} and {b}: fresh V {fa:.2f} -> {fb:.2f}" if ok
                  else f"not confirmed on fresh seeds: {fa} -> {fb} (steps {a}, {b})")
print()
for r in RUNS: print(r, "|", VERDICT.get(r), "| write diff:", DIFF[r])"""),
("code", """summary = {"k": K, "runs": [
    {"task": t, "seed": s, "steps": STEPS[(t, s)], "write_diff": DIFF[(t, s)], "verdict": VERDICT.get((t, s)),
     "interval": [STEPS[(t, s)][i] for i in STATE[(t, s)]] if (t, s) in STATE else None,
     "V": {str(st): v for (rr, st), v in sorted(V.items()) if rr == (t, s)}} for t, s in RUNS],
    "confirmed": sum(str(v).startswith("CONFIRMED") for v in VERDICT.values()),
    "minutes": round((time.time() - T0) / 60, 1)}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1)[:5000])"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown" if k == "md" else "code", "metadata": {}, "source": src,
                 **({} if k == "md" else {"outputs": [], "execution_count": None})} for k, src in CELLS]}
Path(__file__).with_name("gate.ipynb").write_text(json.dumps(nb, indent=1))
print("cells", len(CELLS))
