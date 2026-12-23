"""Local checks for everything a Kaggle run does except vLLM and the GPUs. Run through preflight.ps1."""
import ast, json, re, subprocess, sys, tempfile, time, traceback
from pathlib import Path

repo = Path(sys.argv[1])
cells = ["".join(c["source"]) for c in json.loads((repo / sys.argv[2]).read_text("utf8"))["cells"]
         if c["cell_type"] == "code"]
tmp = Path(tempfile.mkdtemp(prefix="preflight_"))
failed = []


def check(name, fn):
    t = time.time()
    try:
        ok, note = True, fn() or ""
    except Exception as e:
        ok, note = False, str(e) if isinstance(e, AssertionError) else traceback.format_exc()
        failed.append(name)
    print(f"{'PASS' if ok else 'FAIL'} {name} [{time.time() - t:.0f}s] {note}", flush=True)


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, timeout=1800, **kw)
    out = (r.stdout + r.stderr).decode("utf8", "replace")
    assert r.returncode == 0, f"exit {r.returncode}\n{out[-3000:]}"
    return out


def wsl(script):
    return sh(["wsl", "bash", "-s"], input=script.encode())


def archive():
    tgz = tmp / "replay-qa.tgz"   # same command as push.ps1
    sh(["git", "-C", str(repo), "-c", "core.autocrlf=false", "archive", "--format=tar.gz", "-o", str(tgz), "HEAD"])
    posix = f"/mnt/{tgz.drive[0].lower()}{tgz.as_posix()[2:]}"
    wsl(f"""set -e
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
tar xzf '{posix}' -C "$d"
crlf=$(grep -rlI $'\\r' "$d" --include='*.patch' --include='*.py' || true)
[ -z "$crlf" ] || {{ echo "CR bytes in: $crlf"; exit 1; }}
c=~/preflight_cache/tau2-bench
[ -d $c/.git ] || git clone -q https://github.com/sierra-research/tau2-bench.git $c
cd $c; git checkout -qf fc0055dc4e0a316c3f83133267fbd6faaa770992; git clean -qfd
for p in "$d"/patches/*.patch; do git apply --check "$p"; done""")


def notebook():
    help_text = sh([sys.executable, "-m", "replay.run.run", "--help"], cwd=repo)
    known = set(re.findall(r"(?<![\w-])--?[a-zA-Z][\w-]*", help_text))
    used = set()
    for i, src in enumerate(cells):
        if src.startswith("%%bash"):
            sh(["wsl", "bash", "-n"], input=src.split("\n", 1)[1].encode())
            continue
        tree = ast.parse(src, f"cell {i}")
        compile(tree, f"cell {i}", "exec")
        for n in ast.walk(tree):
            if isinstance(n, ast.List):
                s = [e.value if isinstance(e, ast.Constant) else None for e in n.elts]
                if "replay.run.run" in s:
                    used |= {x for x in s[s.index("replay.run.run"):] if str(x).startswith("-")}
            if isinstance(n, ast.keyword) and n.arg == "extra" and isinstance(n.value, ast.List):
                used |= {e.value for e in n.value.elts
                         if isinstance(e, ast.Constant) and str(e.value).startswith("-")}
    assert used, "found no replay.run.run flags in the notebook: the parser is out of date"
    assert not used - known, f"flags run.py does not have: {sorted(used - known)}"
    return f"{len(used)} flags ok"


def model():
    # Ollama's default 4096-token context silently cuts the telecom prompt, so the policy never sees its tools
    (tmp / "Modelfile").write_text("FROM qwen3:1.7b\nPARAMETER num_ctx 16384\n")
    sh(["ollama", "create", "qwen3-preflight", "-f", str(tmp / "Modelfile")])


def rows(tag, name="baselines.jsonl"):
    p = tmp / tag / name
    return [json.loads(line) for line in p.read_text("utf8").splitlines()] if p.exists() else []


import re as _re
_m = _re.search(r'DOMAINS = \["(\w+)"', "".join(cells)) or _re.search(r'"--domain", "(\w+)"', "".join(cells))
DOMAIN = _m.group(1) if _m else "telecom"   # test the domain the notebook runs first


def run(tag, *extra):
    task = json.loads((repo / "data/eligible_tasks.json").read_text("utf8"))[DOMAIN][0]
    log = sh([sys.executable, "-m", "replay.run.run", "--domain", DOMAIN, "--split", "train", "--tasks", task,
              "--max-steps", "20", "--model", "qwen3-preflight", "--extra", '{"extra_body": {"reasoning_effort": "none"}}',  # thinking off: minutes, not half an hour
              "--base-url", "http://127.0.0.1:11434/v1",
              "--api-key", "x", "--user-temperature", "0.7", "--plan-role", "user",
              "--out", str(tmp / tag), *extra], cwd=repo)
    (tmp / f"{tag}.log").write_text(log, "utf8")
    return log


def baselines(tag, n):
    log = run(tag, "--runs", str(n))
    rs = rows(tag)
    bad = [r.get("error", "no trajectory") for r in rs if not r.get("trajectory")]
    assert len(rs) == n and not bad, f"{len(rs)}/{n} rows, errors {bad}\n{log[-3000:]}"
    calls = lambda role: sum(len(m.get("tool_calls") or []) for r in rs for m in r["trajectory"] if m["role"] == role)
    return (f"passed {[r['passed'] for r in rs]}, messages {[len(r['trajectory']) for r in rs]}, "
            f"tool calls assistant={calls('assistant')} user={calls('user')}")


def labels():
    want = sum(not r["passed"] for r in rows("B") if r.get("trajectory"))
    assert want, "stage B left no failed run, so the label path was not exercised"
    log = run("C", "--from-baselines", str(tmp / "B/baselines.jsonl"), "--label",
              "--horizon", "1", "--candidates", "1", "-k", "1")
    ls = rows("C", "labels.jsonl")
    errs = [r["error"] for r in ls if "error" in r]
    assert len(ls) == want and not errs, f"{len(ls)}/{want} label rows, errors {errs}\n{log[-3000:]}"
    forks = len(rows("C", "rollouts.jsonl"))
    assert forks, f"labels written but no fork ran (candidates {[r['candidates'] for r in ls]})"
    return f"{len(ls)} label rows, {forks} forks, labels {[r.get('label') for r in ls]}"


def calibration_flags():
    want = sum(not r["passed"] for r in rows("B") if r.get("trajectory"))
    assert want, "stage B left no failed run, so null-check and localise were not exercised"
    log = run("D", "--from-baselines", str(tmp / "B/baselines.jsonl"), "--null-check", "--localise", "-k", "1")
    nulls, locs = rows("D", "nullcheck.jsonl"), rows("D", "localise.jsonl")
    arms = sorted({r.get("arm") for r in rows("D", "rollouts.jsonl")}, key=str)
    assert nulls and locs and None not in arms, f"nullcheck {len(nulls)}, localise {len(locs)}, arms {arms}\n{log[-3000:]}"
    return f"{len(nulls)} null resumes, {len(locs)} localise rows, arms logged {arms}"


def gpu_memory(t4_gib=15.0, other_gib=1.85, tp_extra_gib=0.5, min_convs=3):
    """The KV cache must hold min_convs full-length conversations at once, not just one.

    One per T4 (calibration v3) made 8 parallel runs queue behind each other for hours.
    other_gib: what vLLM 0.35 kept outside weights and KV cache on one T4 at 0.90 (v1 log:
    15.0 * 0.90 - 7.64 - 4.01). tp_extra_gib: margin for tensor-parallel buffers [unmeasured].
    """
    import re
    import urllib.request
    src = "".join(cells)
    max_len = int(re.search(r'"--max-model-len", "(\d+)"', src).group(1))
    util = float(re.search(r'"--gpu-memory-utilization", "([\d.]+)"', src).group(1))
    tp = 2 if "--tensor-parallel-size" in src else 1
    models = set(re.findall(r'"([\w.-]+/[\w.-]+)"', re.search(r"POLICIES = \[(.*?)\]", src, re.S).group(1)))
    models |= set(re.findall(r'USER_SIM = "([^"]+)"', src))
    out = []
    for m in sorted(models):
        cfg = json.load(urllib.request.urlopen(f"https://huggingface.co/{m}/resolve/main/config.json", timeout=30))
        head = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        conv = 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * head * 2 * max_len / 2**30 / tp
        files = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{m}?blobs=true", timeout=30))["siblings"]
        weights = sum(f.get("size") or 0 for f in files if f["rfilename"].endswith(".safetensors")) / 2**30 / tp
        free = t4_gib * util - weights - other_gib - (tp_extra_gib if tp > 1 else 0)
        assert free >= min_convs * conv, (f"{m}: KV cache {free:.2f} GiB per GPU holds {free / conv:.1f} "
                                          f"{max_len}-token conversations, want {min_convs}")
        out.append(f"{m.split('/')[1]} tp{tp}: {free / conv:.1f} conversations")
    return "; ".join(out)


def replay_flags():
    """Positive control, explore sweep and swap labels (latest) on stage B's saved runs."""
    saved = [json.loads(l) for l in (tmp / "B/baselines.jsonl").read_text("utf8").splitlines()]
    as_passed = tmp / "E_passed.jsonl"   # locally nothing passes: mark the runs passed to exercise the path
    as_passed.write_text("".join(json.dumps({**r, "passed": True}) + "\n" for r in saved if "trajectory" in r), "utf8")
    log = run("E1", "--from-baselines", str(as_passed), "--positive-check")
    pos = rows("E1", "poscheck.jsonl")
    assert pos and all("passed" in r for r in pos), f"poscheck rows {pos}\n{log[-3000:]}"
    log = run("E2", "--from-baselines", str(tmp / "B/baselines.jsonl"), "--sweep", "2", "-k", "1",
              "--label", "--label-arm", "swap", "--label-rule", "latest", "--candidates", "1")
    sweeps, labels = rows("E2", "sweep.jsonl"), rows("E2", "labels.jsonl")
    arms = sorted({r.get("arm") for r in rows("E2", "rollouts.jsonl")}, key=str)
    assert sweeps and labels and not any("error" in r for r in labels) and "explore" in arms, \
        f"sweep {len(sweeps)}, labels {labels}, arms {arms}\n{log[-3000:]}"
    first = next(r for r in saved if "trajectory" in r and not r["passed"])
    step = next(i for i, m in enumerate(first["trajectory"]) if i > 0 and m["role"] == "assistant")
    at = json.dumps({f"{first['task']}/{first['seed']}": [step]})
    log = run("E3", "--from-baselines", str(tmp / "B/baselines.jsonl"), "--sweep-at", at, "-k", "1", "--seed-offset", "100")
    picked = rows("E3", "sweep.jsonl")
    assert len(picked) == 1 and picked[0]["step"] == step and picked[0]["seed_offset"] == 100, f"{picked}\n{log[-3000:]}"
    return (f"{len(pos)} poscheck, {len(sweeps)} sweep rows, labels {[(r['label'], r['reason']) for r in labels]}, "
            f"arms {arms}, sweep-at step {step} seed offset 100")


check("archive: LF only, patches apply", archive)
check("gpu memory: weights + KV cache fit a T4", gpu_memory)
check("notebook: cells compile, flags exist", notebook)
check("ollama: 16k-context model", model)
check("stage A: 1 run", lambda: baselines("A", 1))
check("stage B: 2 runs", lambda: baselines("B", 2))
check("stage C: fork and label", labels)
check("stage D: null-check and localise", calibration_flags)
check("stage E: positive check, sweep, swap labels", replay_flags)
print(f"{'FAILED: ' + ', '.join(failed) if failed else 'ALL PASS'} (logs in {tmp})")
sys.exit(1 if failed else 0)
