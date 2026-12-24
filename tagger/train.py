"""Logistic regression over per-step features; run prediction = argmax step. Leave-task-out (5 group folds).

Reads cache/runs.jsonl (labels.py) and cache/feats.pkl (features.py). Gold actions are not inputs.
Writes cache/predictions.json. Run with any Python that has numpy + scikit-learn.
"""
import collections, json, os, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import baselines as B

HERE = os.path.dirname(os.path.abspath(__file__))
C_LM = 0.003   # fixed before looking at results; sensitivity is printed below


def cheap(run):
    """Per step: position, what the step did, and counts of what happened up to it."""
    s, n = run["steps"], len(run["steps"])
    users = [sum(m["role"] == "user" for m in run["messages"][:x["msg"]]) for x in s]
    tools = [sum(m["role"] == "tool" for m in run["messages"][:x["msg"]]) for x in s]
    w = np.cumsum([x["write"] for x in s])
    e = np.cumsum([x["error"] for x in s])
    return np.array([[i / max(n - 1, 1), np.log1p(i), np.log(n), x["write"], x["call"], x["error"],
                      w[i], e[i], users[i], tools[i]] for i, x in enumerate(s)], float)


def load():
    feats = {}
    with open(os.path.join(HERE, "cache", "feats.pkl"), "rb") as f:
        while True:
            try:
                key, ks, X = pickle.load(f)
            except EOFError:
                break
            feats[key] = (ks, X)
    runs = []
    for line in open(os.path.join(HERE, "cache", "runs.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        key = (r["model"], r["task"], r["seed"])
        if r["label"] is None or key not in feats:
            continue
        ks, X = feats[key]
        assert ks == list(range(len(r["steps"]))), (key, "renderer and labeller disagree on steps")
        r["cheap"], r["lm"] = cheap(r), X.astype(np.float32)
        del r["messages"]
        runs.append(r)
    return runs


def fit_rank(train, test, cols, C):
    stack = lambda rs: np.hstack([np.vstack([r[c] for r in rs]) for c in cols])
    Xtr = stack(train)
    y = np.concatenate([np.arange(len(r["steps"])) == r["label"] for r in train])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    lr = LogisticRegression(C=C, max_iter=2000).fit((Xtr - mu) / sd, y)
    return [list(np.argsort(-lr.decision_function((stack([r]) - mu) / sd), kind="stable")) for r in test]


def metrics(ranks, runs):
    pos = np.array([rk.index(r["label"]) for rk, r in zip(ranks, runs)])
    near = np.array([abs(int(rk[0]) - r["label"]) <= 1 for rk, r in zip(ranks, runs)])
    return np.stack([pos == 0, near, pos < 3, 1 / (pos + 1)], 1)


def uniform(runs):
    """Expected metrics of a uniformly random step (analytic)."""
    out = []
    for r in runs:
        n, k = len(r["steps"]), r["label"]
        out.append([1 / n, (min(k + 1, n - 1) - max(k - 1, 0) + 1) / n, min(3, n) / n,
                    sum(1 / i for i in range(1, n + 1)) / n])
    return np.array(out)


def table(title, results, idx):
    print(f"\n## {title} (n={idx.sum()})\n{'method':22} top1   +-1    top3   MRR")
    for name, m in results.items():
        print(f"{name:22} " + "  ".join(f"{v:.3f}" for v in m[idx].mean(0)))


def main():
    runs = load()
    groups = [r["task"] for r in runs]
    print(f"{len(runs)} labelled failed runs, {len(set(groups))} tasks, {sum(len(r['steps']) for r in runs)} steps")
    models = {"LR cheap only": (["cheap"], 1.0), "LR LM only": (["lm"], C_LM), "LR LM+cheap (tagger)": (["lm", "cheap"], C_LM)}
    models.update({f"  sens. tagger C={c}": (["lm", "cheap"], c) for c in (0.0003, 0.03)})
    simple = {"last step": B.last_step, "last write": B.last_write, "last ok write": B.last_ok_write,
              "first write": B.first_write, "first tool error": B.first_tool_error}
    ranks = collections.defaultdict(lambda: [None] * len(runs))
    for tr, te in GroupKFold(5).split(runs, groups=groups):
        train, test = [runs[i] for i in tr], [runs[i] for i in te]
        prior = B.position_prior([r["label"] / max(len(r["steps"]) - 1, 1) for r in train])
        for name, fn in {**simple, "position prior": prior}.items():
            for i, r in zip(te, test):
                ranks[name][i] = fn(r["steps"])
        for name, (cols, C) in models.items():
            for i, rk in zip(te, fit_rank(train, test, cols, C)):
                ranks[name][i] = [int(x) for x in rk]
    res = {name: metrics(rk, runs) for name, rk in ranks.items()}
    res = {"uniform random": uniform(runs), **res}

    kind = np.array([r["type"] for r in runs])
    ok_writes = np.array([sum(s["write"] and not s["error"] for s in r["steps"]) for r in runs])
    table("all", res, np.ones(len(runs), bool))
    table("wrong_write", res, kind == "wrong_write")
    table("wrong_write with 2+ successful writes (a real choice)", res, (kind == "wrong_write") & (ok_writes >= 2))
    table("omission (label = last step by definition)", res, kind == "omission")
    table("v4 runs only", res, np.array([r["model"] == "v4" for r in runs]))

    # paired bootstrap over tasks: tagger minus comparator, top-1
    rng = np.random.default_rng(0)
    g = np.array(groups)
    ids = [np.flatnonzero(g == t) for t in sorted(set(groups))]
    hard = (kind == "wrong_write") & (ok_writes >= 2)
    print("\ntop-1 difference, tagger minus X, 95% bootstrap over tasks")
    for other in ("last ok write", "first write", "LR cheap only"):
        for sub, mask in (("all", np.ones(len(runs), bool)), ("2+ writes", hard)):
            d = res["LR LM+cheap (tagger)"][:, 0] - res[other][:, 0]
            boot = []
            for _ in range(2000):
                i = np.concatenate([ids[j] for j in rng.integers(len(ids), size=len(ids))])
                boot.append(d[i][mask[i]].mean())
            print(f"  {other:14} {sub:9} {d[mask].mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]")

    print("\nv4 per run (agent step): label / tagger / last ok write")
    for i, r in enumerate(runs):
        if r["model"] == "v4":
            print(f"  {r['task']}/{r['seed']} {r['type']:11} {r['label']:3} {ranks['LR LM+cheap (tagger)'][i][0]:3} {ranks['last ok write'][i][0]:3} of {len(r['steps'])}")
    with open(os.path.join(HERE, "cache", "predictions.json"), "w") as f:
        json.dump([{"model": r["model"], "task": r["task"], "seed": r["seed"], "type": r["type"], "label": r["label"],
                    "pred": {n: int(rk[i][0]) for n, rk in ranks.items()}} for i, r in enumerate(runs)], f)


if __name__ == "__main__":
    main()
