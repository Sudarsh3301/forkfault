"""Pick the assistant steps worth replaying."""

TYPE_WEIGHT = {"read": 0.0, "communicate": 0.5, "write": 1.0}


def _top(scored, k):
    """Steps with the k highest scores; ties go to the earlier step."""
    return [t for _, t in sorted((-s, t) for t, s in scored)[:k]]


def from_tagger(scores, k=4):
    return _top(enumerate(scores), k)


def from_entropy(entropies, types, k=4, min_h=0.4):
    return _top(((t, h * (1 + 0.6 * TYPE_WEIGHT[w]))
                 for t, (h, w) in enumerate(zip(entropies, types, strict=True))
                 if h > min_h), k)


def expand(steps, before=2):
    """Add up to `before` preceding steps to each; deduplicated and sorted."""
    return sorted({u for t in steps for u in range(max(0, t - before), t + 1)})


def candidates(tagger_scores, entropies, types, tagger_k=4):
    return expand(from_tagger(tagger_scores, tagger_k) + from_entropy(entropies, types))
