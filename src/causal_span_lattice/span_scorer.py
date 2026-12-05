"""Observational span scorer for the fixed-identity lattice."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .candidates import (
    B_LABEL,
    E_LABEL,
    I_LABEL,
    O_LABEL,
    S_LABEL,
    candidate_iou_matrix,
    candidate_targets,
    labels_to_spans,
    validate_candidates,
)


@dataclass(frozen=True)
class SpanLatticeConfig:
    feature_size: int = 384
    projection_size: int = 64
    hidden_size: int = 192
    dropout: float = 0.1
    hard_negative_ratio: int = 4
    minimum_negatives: int = 64
    quality_weight: float = 0.5
    ranking_weight: float = 0.25
    boundary_weight: float = 0.25
    ranking_margin: float = 0.5

    def __post_init__(self) -> None:
        if min(self.feature_size, self.projection_size, self.hidden_size) <= 0:
            raise ValueError("Span-lattice dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("Dropout must be in [0,1)")
        if self.hard_negative_ratio <= 0 or self.minimum_negatives <= 0:
            raise ValueError("Hard-negative budgets must be positive")
        weights = (
            self.quality_weight,
            self.ranking_weight,
            self.boundary_weight,
            self.ranking_margin,
        )
        if any(value < 0.0 for value in weights):
            raise ValueError("Span-lattice loss weights must be non-negative")


@dataclass(frozen=True)
class SpanScores:
    existence_logits: Tensor
    quality_logits: Tensor
    energies: Tensor


def hallucination_logit(carrier_logits: Tensor) -> Tensor:
    if carrier_logits.shape[-1] != 5:
        raise ValueError("Carrier logits must have five O/B/I/E/S classes")
    return (
        torch.logsumexp(carrier_logits[..., B_LABEL:], dim=-1)
        - carrier_logits[..., O_LABEL]
    )


def forced_span_scores(
    carrier_logits: Tensor,
    start_logits: Tensor,
    end_logits: Tensor,
    candidates: Tensor,
) -> Tensor:
    """Score complete candidate paths against all-O paths."""

    words = carrier_logits.shape[0]
    if carrier_logits.shape != (words, 5):
        raise ValueError("Carrier logits must have shape [words,5]")
    if start_logits.shape != (words,) or end_logits.shape != (words,):
        raise ValueError("Boundary logits must match response length")
    rows = validate_candidates(candidates, words).to(carrier_logits.device)
    starts, ends = rows[:, 0], rows[:, 1]
    neutral = carrier_logits[:, O_LABEL]
    neutral_prefix = F.pad(neutral.cumsum(dim=0), (1, 0))
    neutral_score = neutral_prefix[ends] - neutral_prefix[starts]
    lengths = ends - starts
    singleton = lengths.eq(1)
    inside_prefix = F.pad(carrier_logits[:, I_LABEL].cumsum(dim=0), (1, 0))
    interior = inside_prefix[ends - 1] - inside_prefix[starts + 1]
    span_score = (
        carrier_logits[starts, B_LABEL] + carrier_logits[ends - 1, E_LABEL] + interior
    )
    span_score = torch.where(singleton, carrier_logits[starts, S_LABEL], span_score)
    # Start/end logits are already explicit numerical features below.  The
    # forced-path feature isolates structured label evidence and avoids double
    # counting those boundary terms.
    return span_score - neutral_score


class SpanLatticeScorer(nn.Module):
    """Assign observational hallucination energy to complete spans."""

    _NUMERIC_FEATURES = 17

    def __init__(self, config: SpanLatticeConfig) -> None:
        super().__init__()
        self.config = config
        width = config.projection_size
        self.response_projection = nn.Linear(config.feature_size, width)
        self.visual_projection = nn.Linear(config.feature_size, width)
        input_size = width * 4 + self._NUMERIC_FEATURES
        self.trunk = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
        )
        self.existence_head = nn.Linear(config.hidden_size, 1)
        self.quality_head = nn.Linear(config.hidden_size, 1)

    def forward(
        self,
        word_features: Tensor,
        visual_features: Tensor,
        carrier_logits: Tensor,
        start_logits: Tensor,
        end_logits: Tensor,
        carrier_labels: Sequence[int] | Tensor,
        candidates: Tensor,
    ) -> SpanScores:
        if word_features.ndim != 2 or visual_features.shape != word_features.shape:
            raise ValueError("Word and visual features must be matching [words,width]")
        words, feature_size = word_features.shape
        if feature_size != self.config.feature_size:
            raise ValueError("Carrier feature width differs from configuration")
        if carrier_logits.shape != (words, 5):
            raise ValueError("Carrier logits must have shape [words,5]")
        if start_logits.shape != (words,) or end_logits.shape != (words,):
            raise ValueError("Boundary logits must match response length")
        parameter = self.response_projection.weight
        tensors = (
            word_features,
            visual_features,
            carrier_logits,
            start_logits,
            end_logits,
        )
        if any(value.device != parameter.device for value in tensors):
            raise ValueError("Carrier tensors and scorer must share one device")
        rows = validate_candidates(candidates, words).to(parameter.device)
        if not rows.shape[0]:
            empty = word_features.new_empty((0,), dtype=parameter.dtype)
            return SpanScores(empty, empty, empty)

        dtype = parameter.dtype
        word_features = word_features.to(dtype=dtype)
        visual_features = visual_features.to(dtype=dtype)
        carrier_logits = carrier_logits.to(dtype=dtype)
        start_logits = start_logits.to(dtype=dtype)
        end_logits = end_logits.to(dtype=dtype)
        starts, ends = rows[:, 0], rows[:, 1]
        lengths = (ends - starts).to(dtype)

        def span_mean(values: Tensor) -> Tensor:
            if values.ndim == 1:
                prefix = F.pad(values.cumsum(dim=0), (1, 0))
                return (prefix[ends] - prefix[starts]) / lengths
            prefix = F.pad(values.cumsum(dim=0), (0, 0, 1, 0))
            return (prefix[ends] - prefix[starts]) / lengths[:, None]

        response_start = self.response_projection(word_features[starts])
        response_end = self.response_projection(word_features[ends - 1])
        response_mean = self.response_projection(span_mean(word_features))
        visual_mean = self.visual_projection(span_mean(visual_features))
        mean_logits = span_mean(carrier_logits)
        hall_mean = span_mean(hallucination_logit(carrier_logits))
        denominator = float(max(1, words))
        geometry = torch.stack(
            (
                lengths / denominator,
                starts.to(dtype) / denominator,
                ends.to(dtype) / denominator,
            ),
            dim=-1,
        )
        source = F.one_hot(rows[:, 2], num_classes=3).to(dtype)
        carrier_spans = labels_to_spans(carrier_labels, strict=True)
        carrier_matrix = candidate_iou_matrix(rows, carrier_spans).to(
            device=parameter.device,
            dtype=dtype,
        )
        carrier_overlap = (
            carrier_matrix.max(dim=1).values
            if carrier_matrix.shape[1]
            else word_features.new_zeros(rows.shape[0], dtype=dtype)
        )
        forced = forced_span_scores(
            carrier_logits,
            start_logits,
            end_logits,
            rows,
        ) / lengths.sqrt().clamp_min(1.0)
        numeric = torch.cat(
            (
                mean_logits,
                start_logits[starts, None],
                end_logits[ends - 1, None],
                hall_mean[:, None],
                geometry,
                source,
                carrier_overlap[:, None],
                rows[:, 3, None].to(dtype),
                forced[:, None],
            ),
            dim=-1,
        )
        if numeric.shape[1] != self._NUMERIC_FEATURES:
            raise RuntimeError("Unexpected span-scorer feature width")
        hidden = self.trunk(
            torch.cat(
                (response_start, response_end, response_mean, visual_mean, numeric),
                dim=-1,
            )
        )
        existence = self.existence_head(hidden).squeeze(-1)
        quality = self.quality_head(hidden).squeeze(-1)
        quality_score = 2.0 * quality.sigmoid() - 1.0
        energies = existence + float(self.config.quality_weight) * quality_score
        if not all(
            torch.isfinite(value).all() for value in (existence, quality, energies)
        ):
            raise FloatingPointError("Span scorer emitted non-finite values")
        return SpanScores(existence, quality, energies)


def span_scorer_loss(
    output: SpanScores,
    candidates: Tensor,
    gold_labels: Sequence[int] | Tensor,
    config: SpanLatticeConfig,
) -> dict[str, Tensor]:
    """Fit existence, IoU quality, ranking, and boundary selection."""

    scores = output.energies
    if any(
        value.shape != scores.shape
        for value in (output.existence_logits, output.quality_logits)
    ) or scores.shape != (candidates.shape[0],):
        raise ValueError("Span scores and candidates differ")
    targets_cpu, matrix_cpu = candidate_targets(candidates, gold_labels)
    targets = targets_cpu.to(device=scores.device, dtype=scores.dtype)
    matrix = matrix_cpu.to(device=scores.device, dtype=scores.dtype)
    positive = targets.ge(0.5)
    negative = ~positive
    budget = min(
        int(negative.sum()),
        max(
            config.minimum_negatives,
            config.hard_negative_ratio * max(1, int(positive.sum())),
        ),
    )
    selected = positive.clone()
    if budget:
        indices = negative.nonzero(as_tuple=False).flatten()
        selected[indices[scores.detach()[indices].topk(budget).indices]] = True
    if not selected.any():
        raise ValueError("Span-scorer loss selected no candidates")

    soft_targets = torch.where(positive, 0.5 + 0.5 * targets, 0.5 * targets)
    existence = F.binary_cross_entropy_with_logits(
        output.existence_logits[selected], soft_targets[selected]
    )
    quality = F.binary_cross_entropy_with_logits(
        output.quality_logits[selected], targets[selected]
    )
    ranking_terms: list[Tensor] = []
    boundary_terms: list[Tensor] = []
    for gold_index in range(matrix.shape[1]):
        overlaps = matrix[:, gold_index].gt(0.0)
        valid = matrix[:, gold_index].ge(0.5)
        if not valid.any():
            continue
        invalid = overlaps & ~valid
        if invalid.any():
            ranking_terms.append(
                F.softplus(
                    float(config.ranking_margin)
                    + scores[invalid].max()
                    - scores[valid].max()
                )
            )
        pool = overlaps.nonzero(as_tuple=False).flatten()
        target_index = matrix[:, gold_index].argmax()
        local_target = (pool == target_index).nonzero(as_tuple=False).flatten()
        if local_target.numel() != 1:
            raise RuntimeError("Best boundary is absent from its candidate pool")
        boundary_terms.append(F.cross_entropy(scores[pool][None], local_target))
    zero = scores.sum() * 0.0
    ranking = torch.stack(ranking_terms).mean() if ranking_terms else zero
    boundary = torch.stack(boundary_terms).mean() if boundary_terms else zero
    total = (
        existence
        + float(config.quality_weight) * quality
        + float(config.ranking_weight) * ranking
        + float(config.boundary_weight) * boundary
    )
    if not torch.isfinite(total):
        raise FloatingPointError("Span-scorer loss is non-finite")
    return {
        "total": total,
        "existence": existence,
        "quality": quality,
        "ranking": ranking,
        "boundary": boundary,
        "positive_candidates": positive.sum().to(scores.dtype),
        "selected_candidates": selected.sum().to(scores.dtype),
    }


__all__ = [
    "SpanLatticeConfig",
    "SpanLatticeScorer",
    "SpanScores",
    "forced_span_scores",
    "hallucination_logit",
    "span_scorer_loss",
]
