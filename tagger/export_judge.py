"""Export the tagger's evaluated runs for an LLM-judge head-to-head -> ../data/judge_input.jsonl (+ _stats.json).

Run after labels.py and train.py (uses cache/runs.jsonl and cache/predictions.json). All step fields are message indices.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CUT = 1500


def compact(i, m):
    content = m.get("content")
    if m["role"] == "tool" and content and len(content) > CUT:
        content = content[:CUT] + "[...cut]"
    calls = [{"name": c["name"], "args": json.dumps(c["arguments"])} for c in m.get("tool_calls") or []]
    return {"i": i, "role": m["role"], "content": content, "tool_calls": calls or None}


def main():
    preds = {(p["model"], p["task"], p["seed"]): p["pred"]
             for p in json.load(open(os.path.join(HERE, "cache", "predictions.json"), encoding="utf-8"))}
    n_agent, n_msg, n_char = [], [], []
    with open(os.path.join(HERE, "cache", "runs.jsonl"), encoding="utf-8") as src, \
         open(os.path.join(DATA, "judge_input.jsonl"), "w", encoding="utf-8") as dst:
        for line in src:
            r = json.loads(line)
            key = (r["model"], r["task"], r["seed"])
            if key not in preds:
                continue
            steps = [s["msg"] for s in r["steps"]]
            row = {"id": "|".join(map(str, key)), "task": r["task"], "model": r["model"], "label_step": steps[r["label"]],
                   "label_type": r["type"], "agent_steps": steps,
                   "tagger_pred": steps[preds[key]["LR LM+cheap (tagger)"]],
                   "last_write_pred": steps[preds[key]["last ok write"]],
                   "messages": [compact(i, m) for i, m in enumerate(r["messages"])]}
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_agent.append(len(steps))
            n_msg.append(len(row["messages"]))
            n_char.append(len(json.dumps(row["messages"], ensure_ascii=False)))
    assert len(n_agent) == len(preds)
    q = lambda x: {"median": float(np.median(x)), "p90": float(np.percentile(x, 90))}
    stats = {"rows": len(n_agent), "agent_steps": q(n_agent), "messages": q(n_msg), "chars_per_run": q(n_char)}
    json.dump(stats, open(os.path.join(DATA, "judge_input_stats.json"), "w"))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
