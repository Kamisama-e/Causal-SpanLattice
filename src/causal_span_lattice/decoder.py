"""Deterministic maximum-weight non-overlap span decoding."""

from __future__ import annotations

from bisect import bisect_right

import torch
from torch import Tensor

from .candidates import validate_candidates


def decode_span_lattice(
    candidates: Tensor,
    energies: Tensor,
    *,
    threshold: float = 2.0,
    exact_candidate_bonus: float = 2.0,
) -> list[tuple[int, int]]:
    """Solve weighted interval scheduling with deterministic tie breaking.

    Ties prefer more anchor-exact candidates, then fewer emitted spans, then
    the lexicographically earlier interval tuple.
    """

    word_count = int(candidates[:, 1].max()) if candidates.numel() else 0
    rows = validate_candidates(candidates, word_count).detach().cpu()
    if energies.shape != (rows.shape[0],) or not torch.isfinite(energies).all():
        raise ValueError("Decoder energies are invalid")
    if not torch.isfinite(torch.tensor(threshold)) or exact_candidate_bonus < 0.0:
        raise ValueError("Decoder calibration is invalid")

    values = energies.detach().to(device="cpu", dtype=torch.float64)
    adjusted = values - float(threshold) + float(exact_candidate_bonus) * rows[:, 3]
    active = [index for index, value in enumerate(adjusted.tolist()) if value > 0.0]
    ordered = sorted(
        active,
        key=lambda index: (int(rows[index, 1]), int(rows[index, 0]), index),
    )
    if not ordered:
        return []

    ordered_ends = [int(rows[index, 1]) for index in ordered]
    predecessor = [
        bisect_right(ordered_ends, int(rows[index, 0]), 0, position) - 1
        for position, index in enumerate(ordered)
    ]

    # cumulative score, exact count, negative span count, emitted spans
    State = tuple[float, int, int, tuple[tuple[int, int], ...]]
    states: list[State] = [(0.0, 0, 0, ())]

    def better(left: State, right: State) -> bool:
        if left[:3] != right[:3]:
            return left[:3] > right[:3]
        return left[3] < right[3]

    for position, index in enumerate(ordered, start=1):
        skip = states[position - 1]
        previous = states[predecessor[position - 1] + 1]
        span = (int(rows[index, 0]), int(rows[index, 1]))
        take: State = (
            previous[0] + float(adjusted[index]),
            previous[1] + int(rows[index, 3]),
            previous[2] - 1,
            previous[3] + (span,),
        )
        states.append(take if better(take, skip) else skip)
    return list(states[-1][3])


__all__ = ["decode_span_lattice"]
