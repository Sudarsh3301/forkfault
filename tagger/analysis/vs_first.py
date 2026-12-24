"""Learned variants vs the stronger rule on multi-write runs (first write). py -3.11"""
import analyze as A
import baselines as B

runs, _ = A.retail()
ranks = A.cv(runs)
first = [B.first_write(r["steps"]) for r in runs]
M = A.masks(runs)
A.show("first write rule", {"first write": first}, runs, M["wrong_write 2+ ok writes"])
for n in A.VARIANTS:
    for s in ("all", "wrong_write 2+ ok writes"):
        print(n, "- first write,", s, A.paired(ranks[n], first, runs, M[s]))
