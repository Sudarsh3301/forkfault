"""Build kaggle/replay.ipynb (python kaggle/make_replay.py): forks v4's saved retail runs on 2x T4.

The setup, install and vLLM serve cells are read from make_notebook.py (parsed, not imported,
so the fidelity notebook is not rebuilt).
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
("md", """# Replay run: positive control, swap labels, explore sweep (retail, 2x T4)

Forks the runs saved by calibration v4 (`data/v4_retail_baselines.jsonl`); no new baselines.
A: 4 passed runs resumed unchanged (a working resume mostly passes).
B: swap vs null on the 4 failures a single gold write can fix (latest rule).
C: policy at temperature 0.7 resumed from 6 steps of 2 failures, 6 samples each (no gold needed).
Each stage streams one line per result."""),
base("UserSecretsClient"),
base("git clone"),
base("VLLM_VERSION}"),
base("def serve("),
("code", """import collections, time
T0 = time.time()
SAVED = [json.loads(l) for l in open(W / "replay-qa/data/v4_retail_baselines.jsonl")]
PICK = {
    "A": [("1", 0), ("7", 0), ("11", 0), ("13", 0)],   # passed, 4 different tasks
    "B": [("8", 1), ("15", 0), ("20", 0), ("20", 1)],  # failed: one wrong or errored write
    "C": [("8", 1), ("15", 0)],
}
def pick(stage):
    rows = [r for r in SAVED if (r["task"], r["seed"]) in PICK[stage]]
    assert len(rows) == len(PICK[stage]), (stage, len(rows))
    path = OUT / f"{stage}_input.jsonl"
    path.write_text("".join(json.dumps(r) + "\\n" for r in rows))
    return path

def run(tag, extra):
    cmd = ["python", "-m", "replay.run.run", "--domain", "retail", "--from-baselines", str(pick(tag)),
           "--workers", "8", "--model", POLICIES[0], "--base-url", "http://localhost:8000/v1",
           "--api-key", "x", "--user-model", USER_SIM, "--user-base-url", USER_URL,
           "--user-api-key", "x", "--user-temperature", "0.7", "--max-steps", "100",
           "--out", str(OUT / tag), *extra]
    t = time.time()
    p = subprocess.Popen(cmd, cwd=W / "replay-qa", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = collections.deque(maxlen=40)
    with open(OUT / f"{tag}.log", "w") as f:
        for line in p.stdout:
            f.write(line); tail.append(line)
            if line.startswith(("poscheck ", "label ", "sweep ", "nullcheck ")) or "saved baselines" in line \\
                    or "Error" in line or "Traceback" in line:
                print(f"[{(time.time()-t)/60:5.1f} min] {line.rstrip()[:300]}", flush=True)
    rc = p.wait()
    print(tag, "exit", rc, f"{time.time()-t:.0f}s", f"| {(time.time()-T0)/60:.1f} min since start", flush=True)
    if rc != 0:
        print("".join(tail))
        raise RuntimeError(f"stage {tag} failed; see {OUT}/{tag}.log")

def rows(tag, name):
    p = OUT / tag / f"{name}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []"""),
("md", """## A. Positive control: passed runs resumed unchanged
Stop rule: fewer than 6 of 8 resumes pass means the resume itself is broken. Debug that first."""),
("code", """run("A", ["--positive-check"])
pos = [r for r in rows("A", "poscheck") if "passed" in r]
print("positive control:", sum(r["passed"] for r in pos), "of", len(pos), "resumes passed")
if len(pos) < 8 or sum(r["passed"] for r in pos) < 6:
    raise RuntimeError("positive control failed: resumed passed runs do not pass again")"""),
("md", """## B. Swap vs null on the 4 single-write failures (latest rule)"""),
("code", """run("B", ["--label", "--label-arm", "swap", "--label-rule", "latest", "--candidates", "4", "-k", "4"])
labels = rows("B", "labels")
for r in labels:
    print(r["task"], r["seed"], "label", r.get("label"), r.get("reason"), "rescuing", r.get("rescuing"),
          {t: (s.get("p_swap"), s.get("p_null")) for t, s in (r.get("soft") or {}).items()}, r.get("error", ""))
if not any(s.get("p_swap", 0) > 0 for r in labels for s in (r.get("soft") or {}).values()):
    print("STOP RULE: no swap passed anywhere: check the swap before scaling")"""),
("md", """## C. Explore sweep: policy at temperature 0.7 from 6 steps, 6 samples each (2 failures)
The step after which the pass rate drops most is where the run was lost; compare it with stage B's label."""),
("code", """run("C", ["--sweep", "6", "-k", "6"])
for (task, seed) in PICK["C"]:
    curve = sorted((r["step"], r["passed"]) for r in rows("C", "sweep") if r["task"] == task and r["seed"] == seed)
    print(task, seed, "pass/6 by step:", curve)"""),
("code", """summary = {
    "positive_control": {"passed": sum(r["passed"] for r in pos), "resumes": len(pos)},
    "labels": [{k: r.get(k) for k in ("task", "seed", "label", "reason", "rescuing", "candidates", "soft", "rollouts", "error")}
               for r in labels],
    "sweep": [{k: r.get(k) for k in ("task", "seed", "step", "passed", "k")} for r in rows("C", "sweep")],
    "minutes": round((time.time() - T0) / 60, 1),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1)[:4000])"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown" if k == "md" else "code", "metadata": {}, "source": src,
                 **({} if k == "md" else {"outputs": [], "execution_count": None})} for k, src in CELLS]}
Path(__file__).with_name("replay.ipynb").write_text(json.dumps(nb, indent=1))
print("cells", len(CELLS))
