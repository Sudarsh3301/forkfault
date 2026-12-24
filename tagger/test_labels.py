"""v4 failed runs -> expected (label type, message index of the decisive step). python test_labels.py"""
import json, os
from tau2.registry import registry
from labels import HERE, agent_steps, gold_writes, label

W, O = "wrong_write", "omission"
EXPECT = {("8", 1): (W, 28), ("15", 0): (O, 16), ("20", 0): (W, 22), ("23", 0): (O, 26), ("23", 1): (W, 22),
          ("20", 1): (W, 36), ("30", 1): (W, 30), ("30", 0): (O, 100)}
tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
seen = 0
for line in open(os.path.join(HERE, "..", "data", "v4_retail_baselines.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    if r["passed"]:
        continue
    k, kind = label(r["trajectory"], gold_writes(tasks[str(r["task"])]))
    assert (kind, agent_steps(r["trajectory"])[k]["msg"]) == EXPECT[str(r["task"]), r["seed"]], (r["task"], r["seed"], kind, k)
    seen += 1
assert seen == len(EXPECT)
print("ok", seen)
