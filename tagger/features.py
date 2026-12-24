"""Frozen Qwen3-0.6B step vectors for the labelled runs in cache/runs.jsonl -> cache/feats.pkl (one record per run).

A step's vector is the mean hidden state (after block 14 of 28) over its rendered tokens. The pass is causal, so it
depends only on the prefix up to that step. Renderer and step splitter are agent-failure-monitor's (imported
read-only). No gold or label is read. Low-memory: runs streamed in and out, the upper blocks are dropped, the trace
is fed in 1024-token chunks with a KV cache, and GPU use is capped so Windows never spills into system RAM.
(AFM's Kev-0.8B measured ~2.7 s/trace here, its conv kernel falls back to Python; too slow for this pass.)
Run with Windows Python 3.11 (torch+cu128). Optional arg: max number of runs (timing).
"""
import json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, "..", "..", "agent-failure-monitor", "scripts"))
import numpy as np
import torch
from cache_feats import step_spans
from render_tau2 import render_tau2
from transformers import AutoModel, AutoTokenizer, DynamicCache

MODEL, LAYER, CHUNK = "Qwen/Qwen3-0.6B", 14, 1024


@torch.no_grad()
def featurize(lm, tok, text):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, starts = enc["input_ids"], np.array(enc["offset_mapping"])[:, 0]
    cache, hidden = DynamicCache(), []
    for a in range(0, len(ids), CHUNK):
        o = lm(input_ids=torch.tensor([ids[a:a + CHUNK]], device="cuda"), past_key_values=cache, use_cache=True)
        hidden.append(o.last_hidden_state[0].float().cpu())
    H = torch.cat(hidden)
    ks, X = [], []
    for k, a, b in step_spans(text):
        i, j = np.searchsorted(starts, a), np.searchsorted(starts, b)   # tokens starting inside [a, b)
        if j > i:
            ks.append(k - 1)   # renderer counts steps from 1
            X.append(H[i:j].mean(0).half().numpy())
    return ks, np.stack(X)


def done_keys(path):
    """Keys already written, so an interrupted pass resumes; a half-written last record is cut off."""
    keys, end = set(), 0
    if os.path.exists(path):
        with open(path, "rb") as f:
            while True:
                try:
                    keys.add(pickle.load(f)[0])
                    end = f.tell()
                except (EOFError, pickle.UnpicklingError):
                    break
        os.truncate(path, end)
    return keys


def main():
    torch.cuda.set_per_process_memory_fraction(0.45)   # 2.7 of 6 GB: fail loudly rather than spill
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    lm = AutoModel.from_pretrained(MODEL, dtype=torch.float16, local_files_only=True, device_map="cuda",
                                   attn_implementation="sdpa").eval()
    lm.layers = lm.layers[:LAYER]
    lm.config.num_hidden_layers = LAYER
    torch.cuda.empty_cache()
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
    out = os.path.join(HERE, "cache", "feats.pkl")
    have, n, t0 = done_keys(out), 0, time.time()
    with open(os.path.join(HERE, "cache", "runs.jsonl"), encoding="utf-8") as src, \
         open(out, "ab") as dst:
        for line in src:
            r = json.loads(line)
            if r["label"] is None or (r["model"], r["task"], r["seed"]) in have:
                continue
            ks, X = featurize(lm, tok, render_tau2(r["messages"]))
            assert np.isfinite(X).all(), "fp16 overflow"
            pickle.dump(((r["model"], r["task"], r["seed"]), ks, X), dst)
            dst.flush()
            n += 1
            if n % 50 == 0:
                print(n, f"{time.time() - t0:.0f}s", flush=True)
            if n >= limit:
                break
    print(f"done {n} runs {time.time() - t0:.0f}s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
