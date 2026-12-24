"""Build kaggle/judge.ipynb (python kaggle/make_judge.py): an LLM judge names the decisive turn of each
failed tau2 retail run, scored against the write-diff label next to the tagger and the last-write rule.

The setup and server cells come from make_notebook.py.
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
("md", """# LLM judge vs tagger: which agent turn broke a failed run? (tau2 retail, 2x T4)

Qwen3-4B-Instruct-2507 reads each failed run (from tau2's shipped results, 4 agent models) and names the
decisive agent turn. Scored against the write-diff label, next to the tagger's and the last-write rule's
out-of-fold predictions on the same runs. One line per run is streamed."""),
base("UserSecretsClient"),
base("git clone"),
base("VLLM_VERSION}"),
base("def serve("),
("code", """import collections
cmd = ["python", "-m", "replay.judge", "--input", str(W / "replay-qa/data/judge_input.jsonl"),
       "--out", str(OUT / "judge"), "--base-url", "http://localhost:8000/v1", "--model", POLICIES[0], "--workers", "16"]
t = time.time()
p = subprocess.Popen(cmd, cwd=W / "replay-qa", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
tail = collections.deque(maxlen=60)
for line in p.stdout:
    tail.append(line)
    if line.startswith("judge ") or "Error" in line or "Traceback" in line:
        print(f"[{(time.time()-t)/60:5.1f} min] {line.rstrip()[:260]}", flush=True)
rc = p.wait()
print("".join(tail))
print("exit", rc, f"{time.time()-t:.0f}s")
if rc != 0:
    raise RuntimeError("judge run failed")"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown" if k == "md" else "code", "metadata": {}, "source": src,
                 **({} if k == "md" else {"outputs": [], "execution_count": None})} for k, src in CELLS]}
Path(__file__).with_name("judge.ipynb").write_text(json.dumps(nb, indent=1))
print("cells", len(CELLS))
