"""Continual-learning test on the cached features: the four agent models arrive one after another.

Same LR, features and C as train.py. Test tasks are never trained on (5 task-grouped folds; held-out predictions
are pooled). Writes cache/continual.json. The 8 v4 runs are left out of the stream.
  frozen    trained on the first model's failures only
  replay    on each arrival: refit on the new model's failures + a buffer of BUF past runs (features and labels, no text)
  retrain   refit on everything seen so far (upper reference; an unbounded buffer would be exactly this)
  new only  refit on the new model's failures alone, no buffer
"""
import json, os
import numpy as np
from sklearn.model_selection import GroupKFold
import baselines as B
from train import HERE, C_LM, load, fit_rank

ORDER = ["gpt-4.1-mini-2025-04-14", "o4-mini-2025-04-16", "gpt-4.1-2025-04-14", "claude-3-7-sonnet-20250219"]
BUF, NS, SEEDS = 50, [0, 5, 10, 20, 40, None], 3


def buffer(train, seen, rng):
    """BUF past runs, split evenly over the models seen so far."""
    out = []
    for m in seen:
        pool = [r for r in train if r["model"] == m]
        out += [pool[i] for i in rng.permutation(len(pool))[:BUF // len(seen)]]
    return out


def main():
    runs = [r for r in load() if r["model"] in ORDER]
    model = np.array([r["model"] for r in runs])
    hits = {}   # (strategy, stage) -> per-run top-1 hit, from the fold where the run's task is held out
    curve = np.zeros((len(NS), SEEDS, len(runs)))
    hit = lambda train, test: [rk[0] == r["label"] for rk, r in zip(fit_rank(train, test, ["lm", "cheap"], C_LM), test)]
    for fold, (tr, te) in enumerate(GroupKFold(5).split(runs, groups=[r["task"] for r in runs])):
        train, test = [runs[i] for i in tr], [runs[i] for i in te]
        of = lambda m: [r for r in train if r["model"] == m]
        rng = np.random.default_rng(fold)

        def put(name, stage, h):
            hits.setdefault((name, stage), np.zeros(len(runs)))[te] = h

        first = hit(of(ORDER[0]), test)
        for name in ("frozen", "replay", "retrain", "new only"):
            put(name, 0, first)
        for s in range(1, len(ORDER)):
            new = of(ORDER[s])
            put("frozen", s, first)
            put("replay", s, hit(buffer(train, ORDER[:s], rng) + new, test))
            put("retrain", s, hit([r for r in train if r["model"] in ORDER[:s + 1]], test))
            put("new only", s, hit(new, test))
        new = of(ORDER[-1])
        for seed in range(SEEDS):
            rng = np.random.default_rng([fold, seed])
            buf, perm = buffer(train, ORDER[:-1], rng), rng.permutation(len(new))
            for j, n in enumerate(NS):
                curve[j, seed, te] = hit(buf + [new[i] for i in perm[:n]], test)
        print("fold", fold, flush=True)

    rule = np.array([B.last_ok_write(r["steps"])[0] == r["label"] for r in runs])
    top1 = lambda h, ms: round(float(h[np.isin(model, ms)].mean()), 3)
    n_by = {m: int((model == m).sum()) for m in ORDER}
    table = []
    for s in range(1, len(ORDER)):
        for name in ("frozen", "replay", "retrain", "new only"):
            table.append({"arrives": ORDER[s], "strategy": name,
                          "new_before": top1(hits[name, s - 1], [ORDER[s]]), "new_after": top1(hits[name, s], [ORDER[s]]),
                          "old_before": top1(hits[name, s - 1], ORDER[:s]), "old_after": top1(hits[name, s], ORDER[:s])})
    n_train = 0.8 * n_by[ORDER[-1]]   # about this many are available per fold for "all"
    out = {"order": ORDER, "n_failed_runs": n_by, "buffer_runs": BUF, "table": table,
           "last_ok_write_rule": {m: top1(rule, [m]) for m in ORDER},
           "curve_model": ORDER[-1], "curve": [{"n": n if n is not None else f"all (~{n_train:.0f})",
                                                "top1": top1(curve[j].mean(0), [ORDER[-1]])} for j, n in enumerate(NS)]}
    json.dump(out, open(os.path.join(HERE, "cache", "continual.json"), "w"), indent=1)
    print(n_by)
    print("rule", out["last_ok_write_rule"])
    print("first-model tagger on", {m: top1(hits["frozen", 0], [m]) for m in ORDER})
    for t in table:
        print(f"{t['arrives'][:10]:11}{t['strategy']:9} new {t['new_before']:.3f}->{t['new_after']:.3f}  old {t['old_before']:.3f}->{t['old_after']:.3f}")
    print("curve", out["curve"])


if __name__ == "__main__":
    main()
