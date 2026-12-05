"""Gold-blind free-boundary candidates with immutable identities."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

import torch
from torch import Tensor

O_LABEL, B_LABEL, I_LABEL, E_LABEL, S_LABEL = range(5)


class CandidateSource(IntEnum):
    """Origin of a candidate interval; values are checkpoint-stable."""

    FREE = 0
    LOCAL = 1
    EXACT = 2


def _label_values(labels: Sequence[int] | Tensor) -> list[int]:
    if isinstance(labels, Tensor):
        if labels.ndim != 1:
            raise ValueError("Boundary labels must be a vector")
        values = labels.detach().to(device="cpu", dtype=torch.long).tolist()
    else:
        values = [int(value) for value in labels]
    if any(value not in range(5) for value in values):
        raise ValueError("Boundary labels must use O/B/I/E/S ids 0..4")
    return values


def labels_to_spans(
    labels: Sequence[int] | Tensor,
    *,
    strict: bool = True,
) -> list[tuple[int, int]]:
    """Convert O/B/I/E/S labels to zero-indexed half-open word intervals."""

    values = _label_values(labels)
    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(values):
        label = values[index]
        if label == O_LABEL:
            index += 1
            continue
        if label == S_LABEL:
            spans.append((index, index + 1))
            index += 1
            continue
        if label == B_LABEL:
            end = index + 1
            while end < len(values) and values[end] == I_LABEL:
                end += 1
            if end < len(values) and values[end] == E_LABEL:
                spans.append((index, end + 1))
                index = end + 1
                continue
        if strict:
            raise ValueError(f"Invalid O/B/I/E/S sequence at word {index}")
        spans.append((index, index + 1))
        index += 1
    return spans


def _local_candidates(
    labels: Sequence[int] | Tensor,
    *,
    radius: int,
) -> list[tuple[int, int, int]]:
    if radius < 0:
        raise ValueError("Boundary radius must be non-negative")
    values = _label_values(labels)
    word_count = len(values)
    rows: list[tuple[int, int, int]] = []
    for anchor_start, anchor_end in labels_to_spans(values, strict=True):
        seen: set[tuple[int, int]] = set()
        for left_delta in range(-radius, radius + 1):
            for right_delta in range(-radius, radius + 1):
                start = anchor_start + left_delta
                end = anchor_end + right_delta
                if (
                    start < 0
                    or end > word_count
                    or start >= end
                    or start >= anchor_end
                    or end <= anchor_start
                    or (start, end) in seen
                ):
                    continue
                seen.add((start, end))
                exact = int(start == anchor_start and end == anchor_end)
                rows.append((start, end, exact))
    return rows


def generate_span_candidates(
    carrier_labels: Sequence[int] | Tensor,
    *,
    max_span_length: int = 32,
    boundary_radius: int = 4,
) -> Tensor:
    """Return unique ``[start,end,source,is_exact]`` candidate rows.

    Gold labels are never accepted by this function. Long carrier spans are
    retained even when they exceed the free-span length bound.
    """

    if max_span_length <= 0:
        raise ValueError("Maximum span length must be positive")
    labels = _label_values(carrier_labels)
    word_count = len(labels)
    if word_count == 0:
        return torch.empty((0, 4), dtype=torch.long)

    rows: dict[tuple[int, int], tuple[int, int]] = {}
    for start in range(word_count):
        for end in range(start + 1, min(word_count, start + max_span_length) + 1):
            rows[(start, end)] = (int(CandidateSource.FREE), 0)

    for start, end, exact in _local_candidates(labels, radius=boundary_radius):
        source = CandidateSource.EXACT if exact else CandidateSource.LOCAL
        current = rows.get((start, end), (int(CandidateSource.FREE), 0))
        if int(source) > current[0]:
            rows[(start, end)] = (int(source), exact)

    output = [
        (start, end, source, exact) for (start, end), (source, exact) in rows.items()
    ]
    output.sort(key=lambda row: (row[0], row[1], -row[2]))
    return torch.tensor(output, dtype=torch.long).reshape(-1, 4)


def validate_candidates(candidates: Tensor, word_count: int) -> Tensor:
    """Validate and return candidates as integer rows without moving devices."""

    if candidates.ndim != 2 or candidates.shape[1] != 4:
        raise ValueError("Span candidates must have shape [count,4]")
    rows = candidates.to(dtype=torch.long)
    if rows.numel() and (
        (rows[:, 0] < 0).any()
        or (rows[:, 1] > word_count).any()
        or (rows[:, 0] >= rows[:, 1]).any()
        or ((rows[:, 2] < 0) | (rows[:, 2] > 2)).any()
        or ((rows[:, 3] < 0) | (rows[:, 3] > 1)).any()
    ):
        raise ValueError("Span candidate semantics are invalid")
    identities = rows[:, :2].detach().cpu().tolist()
    if len({tuple(row) for row in identities}) != len(identities):
        raise ValueError("Span candidates contain duplicate intervals")
    return rows


def candidate_iou_matrix(
    candidates: Tensor,
    spans: Sequence[tuple[int, int]],
) -> Tensor:
    """Return candidate-by-target word IoU on CPU."""

    if candidates.ndim != 2 or candidates.shape[1] != 4:
        raise ValueError("Span candidates must have shape [count,4]")
    if not spans:
        return torch.zeros((candidates.shape[0], 0), dtype=torch.float32)
    targets = torch.tensor(spans, dtype=torch.long)
    if (
        targets.ndim != 2
        or targets.shape[1] != 2
        or (targets[:, 0] < 0).any()
        or (targets[:, 0] >= targets[:, 1]).any()
    ):
        raise ValueError("Target spans are invalid")
    rows = candidates.detach().to(device="cpu", dtype=torch.long)
    starts, ends = rows[:, 0, None], rows[:, 1, None]
    target_starts, target_ends = targets[None, :, 0], targets[None, :, 1]
    intersection = (
        torch.minimum(ends, target_ends) - torch.maximum(starts, target_starts)
    ).clamp_min(0)
    union = (
        torch.maximum(ends, target_ends) - torch.minimum(starts, target_starts)
    ).clamp_min(1)
    return intersection.float() / union.float()


def candidate_targets(
    candidates: Tensor,
    gold_labels: Sequence[int] | Tensor,
) -> tuple[Tensor, Tensor]:
    """Return maximum IoU and the full candidate-by-gold IoU matrix."""

    gold = labels_to_spans(gold_labels, strict=True)
    matrix = candidate_iou_matrix(candidates, gold)
    maximum = (
        matrix.max(dim=1).values
        if matrix.shape[1]
        else torch.zeros(candidates.shape[0], dtype=torch.float32)
    )
    return maximum, matrix


__all__ = [
    "B_LABEL",
    "CandidateSource",
    "E_LABEL",
    "I_LABEL",
    "O_LABEL",
    "S_LABEL",
    "candidate_iou_matrix",
    "candidate_targets",
    "generate_span_candidates",
    "labels_to_spans",
    "validate_candidates",
]
