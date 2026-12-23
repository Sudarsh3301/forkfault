"""Build kaggle/fidelity.ipynb from the cells below (python kaggle/make_notebook.py)."""

import json
from pathlib import Path

CELLS = [
("md", """# Fidelity run: telecom, 2x T4

Needs: accelerator GPU T4 x2 and internet on. Code comes from the attached private dataset `replay-qa`
(built by kaggle/push.ps1); if that is missing, a `GH_TOKEN` secret with read access to the repo is used instead.
Stages: A smoke (one task), B baselines (5 tasks x 3 runs x 2 policies), C labels with hint horizons 1, 3, all.
Stop rules are printed after each stage."""),
("code", """import os, json, subprocess, time, pathlib
try:   # secrets are optional: the code can also come from the attached replay-qa dataset, and the models are public
    from kaggle_secrets import UserSecretsClient
    s = UserSecretsClient()
    for k in ("GH_TOKEN", "HF_TOKEN"):
        try: os.environ[k] = s.get_secret(k)
        except Exception: pass
except Exception:
    pass
W = pathlib.Path("/kaggle/working"); OUT = W / "out"; OUT.mkdir(exist_ok=True)
POLICIES = ["Qwen/Qwen3-4B-Instruct-2507", "Jarrodbarnes/Qwen3-4B-tau2-grpo-v1"]   # 40.4% tau2 retail per its model card
USER_SIM = POLICIES[0]
VLLM_VERSION = ""   # pin here if the latest vLLM does not start on T4 (Turing, compute capability 7.5)"""),
("code", """%%bash
set -e
cd /kaggle/working
rm -rf replay-qa /tmp/tau2-bench
TGZ=$(find /kaggle/input -name 'replay-qa.tgz' 2>/dev/null | head -1)
if [ -n "$TGZ" ]; then mkdir replay-qa && tar xzf "$TGZ" -C replay-qa && echo "code from $TGZ"
else git clone -q https://x-access-token:${GH_TOKEN}@github.com/Sudarsh3301/replay-qa.git && echo "code from GitHub"; fi
git clone -q https://github.com/sierra-research/tau2-bench.git /tmp/tau2-bench
cd /tmp/tau2-bench && git checkout -q fc0055dc4e0a316c3f83133267fbd6faaa770992
sed -i 's/\r$//' /kaggle/working/replay-qa/patches/*.patch && git apply /kaggle/working/replay-qa/patches/tau2-resume-step-count.patch
pip install -q -e .
nvidia-smi --query-gpu=name,memory.total --format=csv"""),
("code", """spec = f"vllm=={VLLM_VERSION}" if VLLM_VERSION else "vllm"
subprocess.run(["pip", "install", "-q", spec], check=True)
subprocess.run(["python", "-c", "import vllm; print('vllm', vllm.__version__)"], check=True)"""),
("code", """# One server on both T4s (tensor parallel 2) plays the agent and the user: half the weights per GPU
# leaves room in the KV cache for several 32k conversations at once. One 4B model per T4 left room for one.
SERVERS = {}
USER_URL = "http://localhost:8000/v1"
def serve(model, gpus="0,1", port=8000):
    old = SERVERS.pop(port, None)
    if old: old.terminate(); old.wait()
    log = open(OUT / f"vllm_{port}.log", "w")
    cmd = ["python", "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(port),
           "--dtype", "half", "--max-model-len", "32768", "--gpu-memory-utilization", "0.90",
           "--tensor-parallel-size", str(len(gpus.split(","))), "--max-num-seqs", "16",
           "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--enable-prefix-caching"]
    SERVERS[port] = subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus}, stdout=log, stderr=subprocess.STDOUT)
    import urllib.request
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2); print("up", model, port); return
        except Exception:
            if SERVERS[port].poll() is not None: raise RuntimeError(open(OUT / f"vllm_{port}.log").read()[-3000:])
            time.sleep(5)
    raise TimeoutError(f"vLLM on {port} did not start; see {OUT}/vllm_{port}.log")

serve(POLICIES[0])   # the user simulator is the same server: USER_SIM == POLICIES[0]"""),
("code", """ELIG = json.load(open(W / "replay-qa/data/eligible_tasks.json"))["telecom"]
TASKS5 = ELIG[:5]
print(len(ELIG), "eligible telecom tasks; using", TASKS5)

def run(tag, policy, tasks, runs, extra=()):
    cmd = ["python", "-m", "replay.run.run", "--domain", "telecom", "--split", "train", "--tasks", *tasks,
           "--runs", str(runs), "--workers", "8", "--model", policy, "--base-url", "http://localhost:8000/v1",
           "--api-key", "x", "--user-model", USER_SIM, "--user-base-url", USER_URL,
           "--user-api-key", "x", "--user-temperature", "0.7", "--out", str(OUT / tag), *extra]
    t = time.time()
    r = subprocess.run(cmd, cwd=W / "replay-qa", capture_output=True, text=True)
    open(OUT / f"{tag}.log", "w").write(r.stdout + r.stderr)
    print(tag, "exit", r.returncode, f"{time.time()-t:.0f}s"); print(r.stdout[-1500:]); print(r.stderr[-1500:])
    if r.returncode != 0:
        raise RuntimeError(f"stage {tag} failed; see {OUT}/{tag}.log")

def rows(tag, name="baselines.jsonl"):
    p = OUT / tag / name
    return [json.loads(l) for l in open(p)] if p.exists() else []"""),
("md", """## A. Smoke: one task, one run
Stop rule: no assistant tool calls in the first 3 turns means a parser or template problem. Fix that first."""),
("code", """run("A_smoke", POLICIES[0], TASKS5[:1], 1)
for r in rows("A_smoke"):
    print({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
    agent_calls = sum(len(m.get("tool_calls") or []) for m in r["trajectory"] if m.get("role") == "assistant")
    user_calls = sum(len(m.get("tool_calls") or []) for m in r["trajectory"] if m.get("role") == "user")
    print("assistant tool calls:", agent_calls, "| user tool calls:", user_calls, "| messages:", len(r["trajectory"]))
    if agent_calls == 0:
        raise RuntimeError("the policy made no tool calls: check the vLLM tool parser and chat template before going on")"""),
("md", """## B. Baselines: 5 tasks x 3 runs, both policies
Record pass rate, agreement of the 3 runs, seconds and tokens per rollout, user tool errors, trace length."""),
("code", """for i, pol in enumerate(POLICIES):
    if i: serve(pol)
    run(f"B_{i}", pol, TASKS5, 3)
    rs = rows(f"B_{i}")
    print(pol, "rows", len(rs)); 
    if rs: print("keys:", sorted(rs[0].keys()))"""),
("code", """import collections
for i, pol in enumerate(POLICIES):
    rs = rows(f"B_{i}")
    by = collections.defaultdict(list)
    for r in rs: by[r.get("task")].append(r.get("passed", r.get("reward")))
    print(pol)
    for t, v in by.items(): print("  task", t, v)
    print("  pass rate", sum(bool(x) for v in by.values() for x in v), "/", sum(len(v) for v in by.values()))"""),
("md", """## C. Labels on the policy with more near-miss failures
Hint horizons 1, 3 and all remaining gold actions (99), on stage B's saved runs of the chosen policy (no new baselines),
limited to the first 4 failed runs, 2 candidate steps each, 2 samples per arm.
Stop rules: null arm flips in more than 30% of forks -> lower user temperature; horizon 99 rescues under half of forks ->
the user simulator or environment is the problem (try Qwen3-8B-AWQ as user); over about 20 minutes per labelled trace -> fewer arms."""),
("code", """CHOSEN = 0   # set to the index of the policy with more near-miss failures
serve(POLICIES[CHOSEN])
failed = [r for r in rows(f"B_{CHOSEN}") if not r["passed"]][:4]
print(len(failed), "failed runs to label:", [(r["task"][:40], r["seed"]) for r in failed])
saved = OUT / "C_input.jsonl"
saved.write_text("".join(json.dumps(r) + "\\n" for r in failed))
for h in (1, 3, 99):
    run(f"C_h{h}", POLICIES[CHOSEN], sorted({r["task"] for r in failed}), 1,
        extra=["--from-baselines", str(saved), "--label", "--horizon", str(h), "--candidates", "2", "-k", "2"])
    for r in rows(f"C_h{h}", "labels.jsonl"):
        print("  h", h, r["task"][:40], r["seed"], "label", r.get("label"), r.get("reason"), f"{r['seconds']}s", r.get("error", ""))"""),
("code", """%%bash
cd /kaggle/working && tar czf out.tgz out && ls -la out.tgz"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown" if k == "md" else "code", "metadata": {}, "source": src,
                 **({} if k == "md" else {"outputs": [], "execution_count": None})} for k, src in CELLS]}
Path(__file__).with_name("fidelity.ipynb").write_text(json.dumps(nb, indent=1))
print("cells", len(CELLS))



