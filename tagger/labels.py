"""Write-diff labels for failed retail runs. Gold actions are used here only, never as tagger input.

Step = 0-based rank among assistant messages. Also writes cache/runs.jsonl for features.py.
Run with the tau2 env and PYTHONPATH set to the repo root. TAU2_RESULTS_DIR: see tau2_paths.py.
"""
import collections, glob, json, os
from replay.run.plans import _key
from tau2_paths import results_dir

HERE = os.path.dirname(os.path.abspath(__file__))
WRITES = {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
          "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
          "return_delivered_order_items"}


def agent_steps(messages):
    """Per assistant message: message index, its write calls as (key, errored), any tool error."""
    steps = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        calls = m.get("tool_calls") or []
        replies = []
        for r in messages[i + 1:]:
            if r["role"] != "tool":
                break
            replies.append(r)
        by_id = {r.get("id"): r for r in replies}
        errs = []
        for n, c in enumerate(calls):
            r = by_id.get(c.get("id")) or (replies[n] if n < len(replies) else None)
            errs.append(r is None or str(r.get("content") or "").startswith("Error"))
        steps.append({"msg": i, "error": any(errs), "call": bool(calls),
                      "write": any(c["name"] in WRITES for c in calls),
                      "writes": [(_key("assistant", c["name"], c["arguments"]), e)
                                 for c, e in zip(calls, errs) if c["name"] in WRITES]})
    return steps


def label(messages, gold_keys):
    """-> (decisive step or None, 'wrong_write' | 'omission' | 'none')."""
    steps = agent_steps(messages)
    for k, s in enumerate(steps):
        if any(not err and key not in gold_keys for key, err in s["writes"]):
            return k, "wrong_write"
    done = {key for s in steps for key, err in s["writes"] if not err}
    if set(gold_keys) - done:
        return len(steps) - 1, "omission"
    return None, "none"


def gold_writes(task):
    c = task.evaluation_criteria
    return {_key(a.requestor, a.name, a.arguments) for a in (c.actions or []) if a.name in WRITES} if c else set()


def main():
    from tau2.registry import registry
    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    runs = []
    for l in open(os.path.join(HERE, "..", "data", "v4_retail_baselines.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        runs.append(("v4", str(r["task"]), r["seed"], r["passed"], r["trajectory"], None))
    for f in sorted(glob.glob(os.path.join(results_dir(), "*retail*.json"))):
        model = os.path.basename(f).split("_retail")[0]
        for s in json.load(open(f, encoding="utf-8"))["simulations"]:
            info = s.get("reward_info")
            if info and str(s["task_id"]) in tasks:
                runs.append((model, str(s["task_id"]), s["trial"], info["reward"] >= 1, s["messages"], info))

    stats = collections.defaultdict(collections.Counter)
    drift = collections.Counter()
    out = []
    for model, tid, seed, passed, msgs, info in runs:
        gold = gold_writes(tasks[tid])
        # label against the gold recorded when the run was scored; tasks.json has changed for some tasks since
        if info and info.get("action_checks") is not None:
            then = {_key(a["action"]["requestor"], a["action"]["name"], a["action"]["arguments"])
                    for a in info["action_checks"] if a["action"]["name"] in WRITES}
            drift["checked"] += 1
            drift["gold_changed"] += then != gold
            gold = then
        k, kind = label(msgs, gold)
        stats[model]["runs"] += 1
        if passed:
            drift["passed"] += 1
            drift["passed_with_wrong_write"] += kind == "wrong_write"
            continue
        stats[model]["failed"] += 1
        stats[model][kind] += 1
        steps = agent_steps(msgs)
        if model == "v4":
            print(f"v4 {tid}/{seed}: {kind} agent_step={k} msg={steps[k]['msg'] if k is not None else None} "
                  f"n_agent={len(steps)} n_msg={len(msgs)} write_msgs={[(s['msg'], [e for _, e in s['writes']]) for s in steps if s['write']]}")
        out.append({"model": model, "task": tid, "seed": seed, "label": k, "type": kind, "messages": msgs,
                    "steps": [{x: s[x] for x in ("msg", "error", "call", "write")} for s in steps]})

    for m, c in stats.items():
        print(m, dict(c))
    print("TOTAL", dict(sum(stats.values(), collections.Counter())))
    print("noise", dict(drift))
    os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
    with open(os.path.join(HERE, "cache", "runs.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)


if __name__ == "__main__":
    main()
