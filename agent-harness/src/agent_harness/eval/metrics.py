"""Evidence metrics and paired bootstrap.

Ranked metrics (coverage@k, recall@k, MRR, alpha-nDCG@k) follow the FreshStack definitions
and are ported from my earlier DevSupport evaluation code. Set metrics measure what the
answerer actually had (evidence seen) and what it relied on (evidence cited).
"""

from __future__ import annotations

import math
import random
from typing import Iterable

from .dataset import Question


def _alpha_dcg(ranking: list[str], groups: list[frozenset[str]], alpha: float, limit: int) -> float:
    seen: set[str] = set()
    covered = [0] * len(groups)
    total = 0.0
    for rank, doc_id in enumerate(ranking[:limit], 1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        gain = 0.0
        for i, group in enumerate(groups):
            if doc_id in group:
                gain += (1 - alpha) ** covered[i]
                covered[i] += 1
        total += gain / math.log2(rank + 1)
    return total


def _alpha_ideal(groups: list[frozenset[str]], alpha: float, limit: int) -> list[str]:
    remaining = set().union(*groups) if groups else set()
    covered = [0] * len(groups)
    ranking: list[str] = []
    while remaining and len(ranking) < limit:
        def gain(doc_id: str) -> float:
            return sum((1 - alpha) ** covered[i] for i, g in enumerate(groups) if doc_id in g)
        best = max(remaining, key=lambda d: (gain(d), d))
        ranking.append(best)
        remaining.remove(best)
        for i, group in enumerate(groups):
            if best in group:
                covered[i] += 1
    return ranking


def ranked_metrics(ranked: list[str], question: Question, ks: Iterable[int] = (5, 10, 20),
                   alpha: float = 0.5) -> dict[str, float]:
    groups = [g for g in question.nuggets]
    relevant = set().union(*groups) if groups else set()
    ks = tuple(ks)
    out = {"mrr": next((1 / r for r, d in enumerate(ranked, 1) if d in relevant), 0.0)}
    ideal = _alpha_ideal(groups, alpha, max(ks))
    for k in ks:
        top = set(ranked[:k])
        ideal_dcg = _alpha_dcg(ideal, groups, alpha, k)
        out[f"coverage@{k}"] = sum(bool(top & g) for g in groups) / len(groups) if groups else 0.0
        out[f"recall@{k}"] = len(top & relevant) / len(relevant) if relevant else 0.0
        out[f"alpha_ndcg@{k}"] = _alpha_dcg(ranked, groups, alpha, k) / ideal_dcg if ideal_dcg else 0.0
    return out


def set_coverage(doc_ids: Iterable[str], question: Question) -> float:
    """Fraction of nuggets supported by at least one document in the set."""
    ids = set(doc_ids)
    groups = question.nuggets
    return sum(bool(ids & g) for g in groups) / len(groups) if groups else 0.0


def _percentile(values: list[float], p: float) -> float:
    pos = (len(values) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def bootstrap_paired(baseline: list[float], candidate: list[float], seed: int = 20261008,
                     samples: int = 2000) -> dict:
    """Mean of (candidate - baseline) with a paired percentile-bootstrap 95% CI."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("paired inputs must be non-empty and equal length")
    diffs = [c - b for b, c in zip(baseline, candidate)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return {"mean_delta": sum(diffs) / n, "ci_low": _percentile(means, 0.025),
            "ci_high": _percentile(means, 0.975), "n": n}
