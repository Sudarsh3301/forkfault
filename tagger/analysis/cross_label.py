"""Write-diff labels for airline/telecom shipped runs (same label() as retail). tau2 env, PYTHONPATH=<repo>;<repo>/tagger."""
import collections, glob, json, os
import labels as L
from replay.run.plans import _key
from tau2_paths import results_dir

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT_WRITES = {
    "airline": {"book_reservation", "cancel_reservation", "send_certificate", "update_reservation_baggages",
                "update_reservation_flights", "update_reservation_passengers"},
    "telecom": {"suspend_line", "resume_line", "send_payment_request", "enable_roaming", "disable_roaming", "refuel_data"},
}

with open(os.path.join(HERE, "cross_runs.jsonl"), "w", encoding="utf-8") as out:
    for dom, writes in AGENT_WRITES.items():
        L.WRITES = writes
        stats = collections.Counter()
        for f in sorted(glob.glob(os.path.join(results_dir(), f"*_{dom}_*.json"))):
            if "no-user" in f or "_op_" in f: continue   # default agent setting only (also keeps run keys unique)
            model = os.path.basename(f).split(f"_{dom}")[0]
            for s in json.load(open(f, encoding="utf-8"))["simulations"]:
                info = s.get("reward_info")
                if not info:
                    continue
                stats["runs"] += 1
                if info["reward"] >= 1:
                    continue
                stats["failed"] += 1
                gold = {_key(a["action"]["requestor"], a["action"]["name"], a["action"]["arguments"])
                        for a in info.get("action_checks") or [] if a["action"]["name"] in writes}
                k, kind = L.label(s["messages"], gold)
                stats[kind] += 1
                if k is None:
                    continue
                steps = L.agent_steps(s["messages"])
                stats["2+ ok writes"] += sum(x["write"] and not x["error"] for x in steps) >= 2 and kind == "wrong_write"
                out.write(json.dumps({"domain": dom, "model": model, "task": f"{dom}:{s['task_id']}", "seed": s["trial"],
                                      "label": k, "type": kind, "messages": s["messages"],
                                      "steps": [{x: t[x] for x in ("msg", "error", "call", "write")} for t in steps]}) + "\n")
        print(dom, dict(stats))

