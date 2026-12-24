"""Extra checks on the same folds. py -3.11 check.py  (writes nothing but stdout)."""
import collections, glob, json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.dirname(HERE)
sys.path.insert(0, AN)
import analyze as A
import baselines as B
from train import cheap, metrics


def extra(name, runs, ranks):
    ok = np.array([sum(s["write"] and not s["error"] for s in r["steps"]) for r in runs])
    typ = np.array([r["type"] for r in runs])
    first = [B.first_write(r["steps"]) for r in runs]
    last = [B.last_ok_write(r["steps"]) for r in runs]
    print(f"\n#### {name} n={len(runs)} omission={np.mean(typ == 'omission'):.3f} no_ok_write={np.mean(ok == 0):.3f} "
          f"multi(2+ ok, any type)={int((ok >= 2).sum())}")
    masks = {"all": typ != "", "wrong_write": typ == "wrong_write",
             "ww 2+": (typ == "wrong_write") & (ok >= 2), "DEPLOYABLE 2+ ok writes": ok >= 2, "0-1 ok writes": ok < 2}
    rks = {"first write": first, "last ok write": last, **ranks}
    for m, mask in masks.items():
        print(f"  [{m}] n={mask.sum()}", " | ".join(f"{n} {metrics(rk, runs)[mask, 0].mean():.3f}/t3 {metrics(rk, runs)[mask, 2].mean():.3f}"
                                                  for n, rk in rks.items()))
        best = max(("first write", "last ok write"), key=lambda n: metrics(rks[n], runs)[mask, 0].mean())
        for n in ranks:
            print(f"      {n} - {best}: {A.paired(ranks[n], rks[best], runs, mask)}")


def retail_part():
    runs, msgs = A.retail()
    r = A.cv(runs)
    keep = {"cheapargs": r["LR cheap+args"], "tagger": r["LR LM+cheap (tagger)"]}
    for nm, cols in (("cheap only", ["cheap"]), ("args only", ["args"])):
        keep[nm] = one(runs, cols)
    extra("retail", runs, keep)
    return runs


def one(runs, cols):
    from sklearn.model_selection import GroupKFold
    out = [None] * len(runs)
    for tr, te in GroupKFold(5).split(runs, groups=[x["task"] for x in runs]):
        for i, rk in zip(te, A.fit([runs[i] for i in tr], [runs[i] for i in te], cols, "lr", 1.0)[0]):
            out[i] = rk
    return out


def cross_part():
    feats = {}
    with open(os.path.join(AN, "cross_feats.pkl"), "rb") as f:
        while True:
            try:
                k, _, X = pickle.load(f)
            except EOFError:
                break
            feats[k] = X.astype(np.float32)
    meta = [json.loads(l) for l in open(os.path.join(AN, "cross_runs.jsonl"), encoding="utf-8")]
    print("\nkeys unique:", len({(x["model"], x["task"], x["seed"]) for x in meta}) == len(meta))
    for dom in ("airline", "telecom"):
        runs = [x for x in meta if x["domain"] == dom and (x["model"], x["task"], x["seed"]) in feats]
        for x in runs:
            x["cheap"], x["args"] = cheap(x), A.args_feats(x["messages"], x["steps"])
            x["lm"] = feats[(x["model"], x["task"], x["seed"])]
        r = A.cv(runs)
        keep = {"cheapargs": r["LR cheap+args"], "tagger": r["LR LM+cheap (tagger)"], "cheap only": one(runs, ["cheap"])}
        extra(dom, runs, keep)
        print("  models:", dict(collections.Counter(x["model"] for x in runs)))


def noise():
    """Passed runs that the labeller would still flag as a wrong write (label false positives)."""
    for dom in ("retail", "airline", "telecom"):
        import labels as L
        src = open(os.path.join(AN, "cross_label.py"), encoding="utf-8-sig").read()
        W = {"retail": set(L.WRITES), "airline": {"book_reservation", "cancel_reservation", "send_certificate", "update_reservation_baggages", "update_reservation_flights", "update_reservation_passengers"},
             "telecom": {"suspend_line", "resume_line", "send_payment_request", "enable_roaming", "disable_roaming", "refuel_data"}}[dom]
        old, L.WRITES = L.WRITES, W
        c = collections.Counter()
        for f in glob.glob(rf"D:\repo\trace-analysis\local\tau2-bench\data\tau2\results\final\*_{dom}_*.json"):
            if "no-user" in f or "_op_" in f:
                continue
            for s in json.load(open(f, encoding="utf-8"))["simulations"]:
                info = s.get("reward_info")
                if not info or info["reward"] < 1:
                    continue
                gold = {L._key(a["action"]["requestor"], a["action"]["name"], a["action"]["arguments"])
                        for a in info.get("action_checks") or [] if a["action"]["name"] in W}
                c["passed"] += 1
                c["flagged_wrong_write"] += L.label(s["messages"], gold)[1] == "wrong_write"
        L.WRITES = old
        print(dom, dict(c), f"{c['flagged_wrong_write'] / c['passed']:.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["noise"]:
        noise()
    else:
        retail_part()
        cross_part()
