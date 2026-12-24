"""Extra numbers on the same data/folds. Variants were fixed before running. py -3.11 analyze.py [cross]"""
import collections, glob, json, os, pickle, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as GBT
from sklearn.linear_model import LogisticRegression as LogReg
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__))
TAG = os.path.dirname(HERE)
sys.path.insert(0, TAG)
import baselines as B
from train import cheap, load, metrics, C_LM

WRITES = {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
          "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
          "return_delivered_order_items", "book_reservation", "cancel_reservation", "send_certificate",
          "update_reservation_baggages", "update_reservation_flights", "update_reservation_passengers",
          "suspend_line", "resume_line", "send_payment_request", "enable_roaming", "disable_roaming", "refuel_data"}


def leaves(x):
    if isinstance(x, dict):
        return [v for y in x.values() for v in leaves(y)]
    if isinstance(x, list):
        return [v for y in x for v in leaves(y)]
    return [] if x is None or isinstance(x, bool) or str(x) == "" else [str(x).lower().lstrip("#")]


def args_feats(messages, steps):
    """Per step: are the write's argument values grounded in earlier turns; is it repeated/followed. No gold."""
    writes = [[c for c in (messages[s["msg"]].get("tool_calls") or []) if c["name"] in WRITES] for s in steps]
    ok = [bool(w) and not s["error"] for w, s in zip(writes, steps)]
    obj = [{(leaves(c["arguments"]) or [""])[0] for c in w} for w in writes]
    name = [{c["name"] for c in w} for w in writes]
    out = []
    for i, s in enumerate(steps):
        f = [0.0] * 12
        if writes[i]:
            prior = messages[:s["msg"]]
            user = " ".join(str(m.get("content") or "") for m in prior if m["role"] == "user").lower()
            tool = " ".join(str(m.get("content") or "") for m in prior if m["role"] == "tool").lower()
            v = [x for c in writes[i] for x in leaves(c["arguments"])] or [""]
            u, t = [x in user for x in v], [x in tool for x in v]
            after = range(i + 1, len(steps))
            f = [np.mean(u), np.mean(t), np.mean([not (a or b) for a, b in zip(u, t)]), np.log1p(len(v)),
                 float(any(obj[i] & obj[j] for j in after)), float(any(name[i] & name[j] for j in after)),
                 float(sum(ok[j] for j in after)), float(sum(ok[:i])), float(sum(ok)),
                 float(ok[i] and not any(ok[j] for j in after)), float(ok[i] and not any(ok[:i])),
                 float(sum(m["role"] == "user" for m in messages[s["msg"]:]))]
        out.append(f)
    return np.array(out, float)


def load_msgs(path):
    return {(r["model"], r["task"], r["seed"]): r["messages"] for r in map(json.loads, open(path, encoding="utf-8"))}


def stack(rs, cols):
    return np.hstack([np.vstack([r[c] for r in rs]) for c in cols])


def fit(train, test, cols, kind="lr", C=1.0):
    X = stack(train, cols)
    y = np.concatenate([np.arange(len(r["steps"])) == r["label"] for r in train])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = lambda rs: (stack(rs, cols) - mu) / sd
    if kind == "gbt":
        m = GBT(max_depth=3, max_iter=100, random_state=0).fit(Z(train), y)
        score = m.predict_proba
        score = lambda A, m=m: m.predict_proba(A)[:, 1]
    elif kind == "pair":   # pairwise ranking: true step minus every other step of the same run
        D = np.vstack([Z([r])[r["label"]] - np.delete(Z([r]), r["label"], 0) for r in train])
        D2 = np.vstack([D, -D])
        m = LogReg(C=C, fit_intercept=False, max_iter=2000).fit(D2, np.r_[np.ones(len(D)), np.zeros(len(D))])
        score = m.decision_function
    else:
        score = LogReg(C=C, max_iter=2000).fit(Z(train), y).decision_function
    return [[int(x) for x in np.argsort(-score(Z([r])), kind="stable")] for r in test], (Z, score)


VARIANTS = {"LR cheap+args": (["cheap", "args"], "lr", 1.0), "GBT cheap+args": (["cheap", "args"], "gbt", 1.0),
            "LR LM+cheap (tagger)": (["lm", "cheap"], "lr", C_LM), "LR LM+cheap+args": (["lm", "cheap", "args"], "lr", C_LM),
            "pairwise LM+cheap+args": (["lm", "cheap", "args"], "pair", C_LM)}


def cv(runs):
    ranks = {n: [None] * len(runs) for n in ["last ok write", *VARIANTS]}
    for tr, te in GroupKFold(5).split(runs, groups=[r["task"] for r in runs]):
        train, test = [runs[i] for i in tr], [runs[i] for i in te]
        for i, r in zip(te, test):
            ranks["last ok write"][i] = B.last_ok_write(r["steps"])
        for n, (cols, kind, C) in VARIANTS.items():
            for i, rk in zip(te, fit(train, test, cols, kind, C)[0]):
                ranks[n][i] = rk
    return ranks


def show(title, ranks, runs, mask):
    print(f"\n## {title} n={mask.sum()}   top1  +-1  top3  MRR")
    for n, rk in ranks.items():
        print(f"{n:24}" + " ".join(f"{v:.3f}" for v in metrics(rk, runs)[mask].mean(0)))


def masks(runs):
    kind = np.array([r["type"] for r in runs])
    ok = np.array([sum(s["write"] and not s["error"] for s in r["steps"]) for r in runs])
    return {"all": kind != "", "wrong_write": kind == "wrong_write",
            "wrong_write 2+ ok writes": (kind == "wrong_write") & (ok >= 2), "omission": kind == "omission"}


def paired(a, b, runs, mask):
    d = metrics(a, runs)[:, 0] - metrics(b, runs)[:, 0]
    g = np.array([r["task"] for r in runs])
    ids = [np.flatnonzero(g == t) for t in sorted(set(g))]
    rng, boot = np.random.default_rng(0), []
    for _ in range(2000):
        i = np.concatenate([ids[j] for j in rng.integers(len(ids), size=len(ids))])
        boot.append(d[i][mask[i]].mean())
    return f"{d[mask].mean():+.3f} [{np.percentile(boot, 2.5):+.3f},{np.percentile(boot, 97.5):+.3f}]"


def retail():
    msgs = load_msgs(os.path.join(TAG, "cache", "runs.jsonl"))
    runs = load()
    for r in runs:
        r["args"] = args_feats(msgs[(r["model"], r["task"], r["seed"])], r["steps"])
    return runs, msgs


def main_retail():
    runs, msgs = retail()
    ranks = cv(runs)
    M = masks(runs)
    for n, m in M.items():
        show(n, ranks, runs, m)
    for n in ("LR LM+cheap+args", "GBT cheap+args", "LR cheap+args", "pairwise LM+cheap+args"):
        for s in ("all", "wrong_write 2+ ok writes"):
            print("top1 diff", n, "- last ok write", s, paired(ranks[n], ranks["last ok write"], runs, M[s]))
            print("top1 diff", n, "- tagger", s, paired(ranks[n], ranks["LR LM+cheap (tagger)"], runs, M[s]))

    print("\n## reviewer effort: agent turns read until the true step (mean / median / p90)")
    order = {"read from start": [r["label"] + 1 for r in runs], "read from end": [len(r["steps"]) - r["label"] for r in runs]}
    order.update({n: [rk.index(r["label"]) + 1 for rk, r in zip(ranks[n], runs)] for n in ("last ok write", "LR LM+cheap (tagger)")})
    for n, v in order.items():
        print(f"{n:24}{np.mean(v):.2f} {np.median(v):.0f} {np.percentile(v, 90):.0f}")

    print("\n## per agent model top1 (n, rule, tagger)")
    for mo in sorted({r["model"] for r in runs}):
        m = np.array([r["model"] == mo for r in runs])
        print(mo, m.sum(), *(f"{metrics(ranks[n], runs)[m, 0].mean():.3f}" for n in ("last ok write", "LR LM+cheap (tagger)")))

    # failure types, from recorded gold actions
    gold = {}
    for f in glob.glob(r"D:\repo\trace-analysis\local\tau2-bench\data\tau2\results\final\*retail*.json"):
        mo = os.path.basename(f).split("_retail")[0]
        for s in json.load(open(f, encoding="utf-8"))["simulations"]:
            gold[(mo, str(s["task_id"]), s["trial"])] = [a["action"] for a in (s["reward_info"] or {}).get("action_checks") or []
                                                         if a["action"]["name"] in WRITES]
    tool, how, total = collections.Counter(), collections.Counter(), collections.Counter()
    for r in runs:
        key = (r["model"], r["task"], r["seed"])
        ms = msgs[key]
        for s in r["steps"]:
            total.update(c["name"] for c in ms[s["msg"]].get("tool_calls") or [] if c["name"] in WRITES)
        if r["type"] != "wrong_write" or key not in gold:
            continue
        g = gold[key]
        first = lambda a: (leaves(a) or [""])[0]
        same = lambda c, a: c["name"] == a["name"] and json.dumps(c["arguments"], sort_keys=True) == json.dumps(a["arguments"], sort_keys=True)
        calls = [c for c in ms[r["steps"][r["label"]]["msg"]]["tool_calls"] if c["name"] in WRITES]
        c = next((c for c in calls if not any(same(c, a) for a in g)), calls[0])
        tool[c["name"]] += 1
        if any(a["name"] == c["name"] and first(a["arguments"]) == first(c["arguments"]) for a in g):
            how["right action, right target, wrong details"] += 1
        elif any(first(a["arguments"]) == first(c["arguments"]) for a in g):
            how["wrong action on the right target"] += 1
        else:
            how["touched a target it should not have"] += 1
    print("\n## wrong-write rows by tool (wrong / all calls)", {t: f"{n}/{total[t]}" for t, n in tool.most_common()})
    print("how wrong", dict(how), sum(how.values()))


def run_detection():
    """Can a run be told failed vs passed? All shipped retail runs, leave-task-out."""
    rows = []
    sys.path.insert(0, TAG)
    for f in sorted(glob.glob(r"D:\repo\trace-analysis\local\tau2-bench\data\tau2\results\final\*retail*.json")):
        for s in json.load(open(f, encoding="utf-8"))["simulations"]:
            if not s.get("reward_info"):
                continue
            ms = s["messages"]
            steps = []
            for i, m in enumerate(ms):
                if m["role"] == "assistant":
                    calls, rep = m.get("tool_calls") or [], []
                    for x in ms[i + 1:]:
                        if x["role"] != "tool":
                            break
                        rep.append(x)
                    steps.append({"msg": i, "call": bool(calls), "write": any(c["name"] in WRITES for c in calls),
                                  "error": any(str(x.get("content") or "").startswith("Error") for x in rep)})
            r = {"messages": ms, "steps": steps}
            a = args_feats(ms, steps)
            c = cheap(r)
            w = a[[x["write"] for x in steps]]
            agg = np.r_[w.mean(0), w.max(0), w.min(0)] if len(w) else np.zeros(36)
            x = np.r_[agg, len(steps), len(ms), len(w), sum(x["error"] for x in steps), c[-1]]
            rows.append((str(s["task_id"]), s["reward_info"]["reward"] < 1, x, len(steps)))
    task = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); X = np.array([r[2] for r in rows])
    p = np.zeros((2, len(y)))
    for tr, te in GroupKFold(5).split(X, groups=task):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        p[0, te] = LogReg(max_iter=5000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
        p[1, te] = GBT(max_depth=3, max_iter=100, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f"\n## failed-vs-passed AUROC, {len(y)} runs, {y.sum()} failed  (overall / within same task)")
    for n, s in (("turn count only", np.array([r[3] for r in rows], float)), ("LR", p[0]), ("GBT", p[1])):
        num = den = 0
        for t in set(task):
            a, b = s[(task == t) & y], s[(task == t) & ~y]
            num += (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum(); den += len(a) * len(b)
        print(f"{n:16}{roc_auc_score(y, s):.3f} / {num / den:.3f}")


def cross():
    src, _ = retail()
    msgs = load_msgs(os.path.join(HERE, "cross_runs.jsonl"))
    feats = {}
    with open(os.path.join(HERE, "cross_feats.pkl"), "rb") as f:
        while True:
            try:
                k, ks, X = pickle.load(f)
            except (EOFError, pickle.UnpicklingError):
                break
            feats[k] = X.astype(np.float32)
    meta = [json.loads(l) for l in open(os.path.join(HERE, "cross_runs.jsonl"), encoding="utf-8")]
    for dom in ("airline", "telecom"):
        allr = [r for r in meta if r["domain"] == dom]
        runs = [r for r in allr if (r["model"], r["task"], r["seed"]) in feats]
        print(f"\n######## {dom}: {len(runs)}/{len(allr)} runs featurised, {len({r['task'] for r in runs})} tasks")
        if len(runs) < 0.99 * len(allr):
            print("incomplete, skipped")
            continue
        for r in runs:
            k = (r["model"], r["task"], r["seed"])
            r["cheap"], r["args"], r["lm"] = cheap(r), args_feats(r["messages"], r["steps"]), feats[k]
        ranks = {"last ok write": [B.last_ok_write(r["steps"]) for r in runs]}
        for n, (cols, kind, C) in VARIANTS.items():
            ranks[f"retail-> {n}"] = fit(src, runs, cols, kind, C)[0]
        ranks["first write"] = [B.first_write(r["steps"]) for r in runs]
        M = masks(runs)
        for n in VARIANTS:
            for s in ("all", "wrong_write 2+ ok writes"):
                print("CI", n, s, "vs first", paired(ranks[f"retail-> {n}"], ranks["first write"], runs, M[s]), "vs lastok", paired(ranks[f"retail-> {n}"], ranks["last ok write"], runs, M[s]))
        for n, m in M.items():
            show(f"{dom} zero-shot from retail: {n}", ranks, runs, m)
        print("tagger - rule (all)", paired(ranks["retail-> LR LM+cheap (tagger)"], ranks["last ok write"], runs, M["all"]))
        # continual: retail + n runs of the new domain (from training tasks only)
        hit = collections.defaultdict(lambda: np.zeros(len(runs)))
        for fold, (tr, te) in enumerate(GroupKFold(5).split(runs, groups=[r["task"] for r in runs])):
            perm = np.random.default_rng(fold).permutation(tr)
            for n in (0, 25, 50, 100, len(tr)):
                label = "all" if n == len(tr) else n
                for name, train in (("retail+new", src + [runs[i] for i in perm[:n]]), ("new only", [runs[i] for i in perm[:n]])):
                    if not train:
                        continue
                    rk = fit(train, [runs[i] for i in te], ["lm", "cheap"], "lr", C_LM)[0]
                    hit[(name, label)][te] = [x[0] == runs[i]["label"] for x, i in zip(rk, te)]
        old = lambda extra: fit(src, src, ["lm", "cheap"], "lr", C_LM)[0]
        for k, v in hit.items():
            print("tagger", k, " ".join(f"{n}={v[m].mean():.3f}" for n, m in M.items()))


if __name__ == "__main__":
    if sys.argv[1:] == ["cross"]:
        cross()
    else:
        main_retail()
        run_detection()

