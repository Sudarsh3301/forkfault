"""features.py's featurize() on cross_runs.jsonl (airline first) -> analysis/cross_feats.pkl. Windows py 3.11."""
import json, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import features as F
import torch
from transformers import AutoModel, AutoTokenizer

torch.cuda.set_per_process_memory_fraction(0.45)
tok = AutoTokenizer.from_pretrained(F.MODEL, local_files_only=True)
lm = AutoModel.from_pretrained(F.MODEL, dtype=torch.float16, local_files_only=True, device_map="cuda",
                               attn_implementation="sdpa").eval()
lm.layers = lm.layers[:F.LAYER]
lm.config.num_hidden_layers = F.LAYER
out = os.path.join(HERE, "cross_feats.pkl")
have, n, bad, t0 = F.done_keys(out), 0, 0, time.time()
with open(os.path.join(HERE, "cross_runs.jsonl"), encoding="utf-8") as src, open(out, "ab") as dst:
    for line in src:
        r = json.loads(line)
        key = (r["model"], r["task"], r["seed"])
        if key in have:
            continue
        try:
            ks, X = F.featurize(lm, tok, F.render_tau2(r["messages"]))
            assert ks == list(range(len(r["steps"]))), "step mismatch"
        except Exception as e:
            bad += 1
            print("skip", key, repr(e)[:150], flush=True)
            continue
        pickle.dump((key, ks, X), dst)   # ponytail: 3-tuple unlike features.py, read by analyze.py only
        dst.flush()
        n += 1
        if n % 100 == 0:
            print(n, f"{time.time() - t0:.0f}s", flush=True)
print(f"done {n} skipped {bad} {time.time() - t0:.0f}s")
