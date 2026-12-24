import check as C, numpy as np, pickle, json, os
A, B = C.A, C.B
def comp(s):
    w = sum(x["write"] and not x["error"] for x in s)
    return (B.first_write if w >= 2 else B.last_ok_write)(s)
def show(n, runs, r):
    m = np.ones(len(runs), bool); c = [comp(x["steps"]) for x in runs]
    print(n, "composite rule", round(C.metrics(c, runs)[:, 0].mean(), 3), "cheap+args - composite", A.paired(r["LR cheap+args"], c, runs, m),
          "| cheap+args - cheap only", A.paired(r["LR cheap+args"], C.one(runs, ["cheap"]), runs, m))
runs, _ = A.retail(); show("retail", runs, A.cv(runs))
meta = [json.loads(l) for l in open(os.path.join(C.AN, "cross_runs.jsonl"), encoding="utf-8")]
runs = [x for x in meta if x["domain"] == "airline"]
for x in runs:
    x["cheap"], x["args"] = C.cheap(x), A.args_feats(x["messages"], x["steps"]); x["lm"] = np.zeros((len(x["steps"]), 1))
A.VARIANTS = {"LR cheap+args": A.VARIANTS["LR cheap+args"]}
show("airline", runs, A.cv(runs))
