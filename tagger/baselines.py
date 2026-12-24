"""Baselines. Each returns a full ranking of a failed run's agent steps (best first), so all metrics apply.

A run is the list of per-step dicts from labels.py: {"error", "call", "write"}. No label or gold is read,
except position_prior, which is fitted on the training folds' relative positions.
"""
import numpy as np


def first_then_rest(first, n):
    """`first` in order, then the other steps latest-first."""
    return list(first) + [i for i in range(n - 1, -1, -1) if i not in set(first)]


def last_step(steps):
    return first_then_rest([], len(steps))


def last_write(steps):
    return first_then_rest([i for i in range(len(steps) - 1, -1, -1) if steps[i]["write"]], len(steps))


def first_write(steps):
    return first_then_rest([i for i, s in enumerate(steps) if s["write"]], len(steps))


def last_ok_write(steps):
    """Last write that did not error, then other writes latest-first."""
    w = [i for i in range(len(steps) - 1, -1, -1) if steps[i]["write"]]
    return first_then_rest(sorted(w, key=lambda i: steps[i]["error"]), len(steps))


def first_tool_error(steps):
    return first_then_rest([i for i, s in enumerate(steps) if s["error"]], len(steps))


def position_prior(train_rel):
    """Mode of the label's relative position (20 bins) on the training folds."""
    hist, edges = np.histogram(train_rel, bins=20, range=(0, 1))
    mode = (edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2
    return lambda steps: sorted(range(len(steps)), key=lambda i: (abs(i / max(len(steps) - 1, 1) - mode), -i))
