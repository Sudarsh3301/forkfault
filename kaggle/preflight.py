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


def run(tag, *extra):
    task = json.loads((repo / "data/eligible_tasks.json").read_text("utf8"))["telecom"][0]
    log = sh([sys.executable, "-m", "replay.run.run", "--domain", "telecom", "--split", "train", "--tasks", task,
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


check("archive: LF only, patches apply", archive)
check("notebook: cells compile, flags exist", notebook)
check("ollama: 16k-context model", model)
check("stage A: 1 run", lambda: baselines("A", 1))
check("stage B: 2 runs", lambda: baselines("B", 2))
check("stage C: fork and label", labels)
check("stage D: null-check and localise", calibration_flags)
print(f"{'FAILED: ' + ', '.join(failed) if failed else 'ALL PASS'} (logs in {tmp})")
sys.exit(1 if failed else 0)
