"""Cross-model transfer and the 4 swap-verified picks, for the 22-feature model (LR cheap+args).
Run from tagger/analysis: py -3.11 review/xmodel.py"""
import os, sys
import numpy as np
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import retail, fit, cv
import baselines as B

runs, _ = retail()
print("step keys:", sorted(runs[0]["steps"][0]))
SRC = "gpt-4.1-mini-2025-04-14"
for cols, C, name in [(["cheap", "args"], 1.0, "LR cheap+args")]:
    hit = {}
    for tr, te in GroupKFold(5).split(runs, groups=[r["task"] for r in runs]):  # test tasks never trained on
        train = [runs[i] for i in tr if runs[i]["model"] == SRC]
        test = [runs[i] for i in te if runs[i]["model"] not in (SRC, "v4")]
        for r, rk in zip(test, fit(train, test, cols, "lr", C)[0]):
            hit.setdefault(r["model"], []).append((rk[0] == r["label"], B.last_ok_write(r["steps"])[0] == r["label"]))
    print(f"\n{name}, trained on {SRC} only (held-out tasks)")
    for m, h in sorted(hit.items()):
        h = np.array(h)
        print(f"  {m:28} n={len(h):3}  model {h[:,0].mean():.3f}  rule {h[:,1].mean():.3f}")

ranks = cv(runs)
print("\nSwap-verified runs: label and top pick (step index into r['steps'])")
for r_i, r in enumerate(runs):
    if r["model"] == "v4" and (r["task"], r["seed"]) in {("8", 1), ("15", 0), ("20", 0), ("20", 1)}:
        print(f"  v4|{r['task']}|{r['seed']}  label {r['label']}  cheap+args {ranks['LR cheap+args'][r_i][0]}"
              f"  LM tagger {ranks['LR LM+cheap (tagger)'][r_i][0]}  rule {ranks['last ok write'][r_i][0]}")
