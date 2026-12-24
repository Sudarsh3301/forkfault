"""Same leave-task-out CV and variants as retail, run inside airline and telecom. py -3.11"""
import json, os, pickle
import numpy as np
import analyze as A
import baselines as B
from train import cheap

feats = {}
with open(os.path.join(A.HERE, "cross_feats.pkl"), "rb") as f:
    while True:
        try:
            k, _, X = pickle.load(f)
        except EOFError:
            break
        feats[k] = X.astype(np.float32)
meta = [json.loads(l) for l in open(os.path.join(A.HERE, "cross_runs.jsonl"), encoding="utf-8")]
for dom in ("airline", "telecom"):
    runs = [r for r in meta if r["domain"] == dom and (r["model"], r["task"], r["seed"]) in feats]
    for r in runs:
        r["cheap"], r["args"] = cheap(r), A.args_feats(r["messages"], r["steps"])
        r["lm"] = feats[(r["model"], r["task"], r["seed"])]
    ranks = A.cv(runs)
    ranks["first write"] = [B.first_write(r["steps"]) for r in runs]
    ranks["last step"] = [B.last_step(r["steps"]) for r in runs]
    M = A.masks(runs)
    for n, m in M.items():
        A.show(f"{dom} in-domain: {n}", ranks, runs, m)
    for n in A.VARIANTS:
        print("CI", n, "- first write, all", A.paired(ranks[n], ranks["first write"], runs, M["all"]))
