"""Where tau2's shipped results are: TAU2_RESULTS_DIR, else a tau2-bench clone in the repo root (as in the README)."""
import os


def results_dir():
    d = os.environ.get("TAU2_RESULTS_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "tau2-bench", "data", "tau2", "results", "final")
    if not os.path.isdir(d):
        raise SystemExit(f"tau2 results dir not found: {d}\nSet TAU2_RESULTS_DIR to tau2-bench/data/tau2/results/final.")
    return d
