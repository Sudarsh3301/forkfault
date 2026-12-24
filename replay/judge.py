"""LLM judge baseline: ask a chat model which agent turn of a failed run is the decisive error.

    python -m replay.judge --input data/judge_input.jsonl --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3-4B-Instruct-2507 --out out/judge

Reads rows exported by tagger/ (messages, agent_steps, label_step, tagger_pred, last_write_pred) and
writes judge.jsonl (one row per run) and summary.json (top-1 and within-one-agent-turn accuracy for the
judge, the tagger and the last-write rule on the same runs). Standard library only.
"""
import argparse
import json
import re
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = """Below is a conversation between a customer-service agent for an online store and a customer. \
The agent can call tools that read and change the store's database.

The conversation FAILED: when it ended, the database was not in the state the customer's request required.

Find the single agent turn that is the decisive error: the agent turn where the agent did something that made \
the outcome wrong (a wrong or missing action, wrong arguments, or a false statement), such that fixing that \
turn would most likely have fixed the outcome.

{transcript}

Answer with JSON only, like {{"turn": 12}}, where the number is one of these agent turns: {choices}."""

ROLE = {"assistant": "agent", "user": "customer", "tool": "tool result", "system": "system"}


def render(row):
    lines = []
    for m in row["messages"]:
        if m["role"] == "system":
            continue
        body = m.get("content") or ""
        calls = m.get("tool_calls") or []
        if calls:
            body = (body + " " if body else "") + " ".join(f"CALL {c['name']}({json.dumps(c.get('arguments', {}))})" for c in calls)
        lines.append(f"[turn {m['i']}] {ROLE.get(m['role'], m['role'])}: {body}")
    return "\n".join(lines)


def ask(base_url, model, api_key, prompt, timeout=600):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                         "temperature": 0, "max_tokens": 32}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def parse(text, choices):
    """The turn the judge named, snapped to the nearest agent turn; None if it named no number."""
    m = re.search(r"-?\d+", text or "")
    if not m:
        return None, False
    n = int(m.group())
    if n in choices:
        return n, True
    return min(choices, key=lambda c: abs(c - n)), False


def near(pred, label, steps):
    """Within one agent turn: the prediction and the label are the same or adjacent agent steps."""
    if pred is None or label not in steps or pred not in steps:
        return False
    return abs(steps.index(pred) - steps.index(label)) <= 1


def judge_one(a, row):
    prompt = PROMPT.format(transcript=render(row), choices=", ".join(map(str, row["agent_steps"])))
    t = time.perf_counter()
    try:
        r = ask(a.base_url, a.model, a.api_key, prompt)
        text = r["choices"][0]["message"]["content"]
        pred, valid = parse(text, row["agent_steps"])
        out = {"text": text, "pred": pred, "valid": valid, "usage": r.get("usage", {})}
    except Exception as e:  # too long for the context window, server error: counted as a miss
        out = {"error": repr(e)[:300], "pred": None, "valid": False, "usage": {}}
    out["seconds"] = round(time.perf_counter() - t, 2)
    return out


def score(rows, key):
    preds = [(r[key], r["label_step"], r["agent_steps"]) for r in rows]
    return {"top1": round(sum(p == l for p, l, _ in preds) / len(preds), 3),
            "within_one_turn": round(sum(near(p, l, s) for p, l, s in preds) / len(preds), 3), "n": len(preds)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default="x")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="first N rows only (for a smoke test)")
    a = p.parse_args(argv)
    rows = [json.loads(l) for l in open(a.input, encoding="utf8")]
    rows = rows[:a.limit] if a.limit else rows
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    done = []
    with ThreadPoolExecutor(a.workers) as pool, open(out / "judge.jsonl", "w", encoding="utf8") as f:
        for row, res in zip(rows, pool.map(lambda r: judge_one(a, r), rows)):
            row = {k: v for k, v in row.items() if k != "messages"}
            row["judge_pred"], row["judge"] = res["pred"], res
            f.write(json.dumps(row) + "\n")
            done.append(row)
            print("judge", json.dumps({"id": row["id"], "label": row["label_step"], "judge": res["pred"],
                                       "tagger": row.get("tagger_pred"), "seconds": res["seconds"],
                                       "error": res.get("error", "")[:80]}), flush=True)
    wall = time.perf_counter() - t0
    summary = {"model": a.model, "n": len(done), "wall_seconds": round(wall, 1),
               "errors": sum("error" in r["judge"] for r in done),
               "invalid_or_snapped": sum(not r["judge"]["valid"] for r in done),
               "median_prompt_tokens": statistics.median([r["judge"]["usage"].get("prompt_tokens", 0) for r in done]),
               "judge": score(done, "judge_pred")}
    for key in ("tagger_pred", "last_write_pred"):
        if all(key in r for r in done):
            summary[key.replace("_pred", "")] = score(done, key)
    for kind in sorted({r.get("label_type") for r in done}):
        sub = [r for r in done if r.get("label_type") == kind]
        summary[f"by_type_{kind}"] = {k: score(sub, f"{k}_pred") for k in ("judge", "tagger", "last_write")
                                      if all(f"{k}_pred" in r for r in sub)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
