"""Rank-only preference construction for formation-energy DPO."""

import numpy as np


def target_distance_rank_scores(
    values,
    target: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank values by rounded absolute distance from a scalar target."""
    if not np.isfinite(target):
        raise ValueError("Formation-energy target must be finite")
    values = np.asarray(values, dtype=float)
    distances = np.round(np.abs(values - target), decimals=8)
    scores = normalize_rank_scores(distances, lower_is_better=True)
    return scores, distances


def normalize_rank_scores(values, lower_is_better: bool = True) -> np.ndarray:
    """Replace scalar labels with batch-local rank scores in ``[0, 1]``."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"Expected one-dimensional values, got shape={values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Formation-energy labels must be finite")
    if values.size == 0:
        return np.empty(0, dtype=float)
    if values.size == 1:
        return np.ones(1, dtype=float)

    order = np.argsort(values if lower_is_better else -values, kind="stable")
    scores = np.empty(values.size, dtype=float)
    denominator = values.size - 1
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        mean_rank = (start + end - 1) / 2.0
        scores[order[start:end]] = 1.0 - mean_rank / denominator
        start = end
    return scores


def build_mirrored_rank_pairs(
    rank_scores,
    max_pairs: int | None = None,
    tie_tolerance: float = 0.0,
):
    """Pair best-vs-worst ranks and return mean-normalized rank-gap weights."""
    rank_scores = np.asarray(rank_scores, dtype=float)
    if rank_scores.ndim != 1:
        raise ValueError(f"Expected one-dimensional rank scores, got shape={rank_scores.shape}")
    if not np.isfinite(rank_scores).all():
        raise ValueError("Rank scores must be finite")
    if tie_tolerance < 0:
        raise ValueError("tie_tolerance must be non-negative")

    pair_count = rank_scores.size // 2
    if max_pairs is not None:
        pair_count = min(pair_count, int(max_pairs))
    if pair_count <= 0:
        empty_i = np.empty(0, dtype=int)
        return empty_i, empty_i.copy(), np.empty(0, dtype=float)

    order = np.argsort(-rank_scores, kind="stable")
    winner_idx = order[:pair_count]
    loser_idx = order[-pair_count:][::-1]
    advantages = rank_scores[winner_idx] - rank_scores[loser_idx]
    keep = advantages > tie_tolerance
    winner_idx = winner_idx[keep]
    loser_idx = loser_idx[keep]
    advantages = advantages[keep]
    if advantages.size == 0:
        return winner_idx, loser_idx, np.empty(0, dtype=float)

    weights = advantages / advantages.mean()
    return winner_idx, loser_idx, weights
