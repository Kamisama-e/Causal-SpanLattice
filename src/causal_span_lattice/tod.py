"""Twin-Effect One-Pass Distillation (TOD)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .candidates import candidate_iou_matrix, validate_candidates
from .pcse import TwinEffects
from .span_scorer import SpanScores


@dataclass(frozen=True)
class TwinEffectConfig:
    feature_size: int = 384
    projection_size: int = 48
    hidden_size: int = 192
    dropout: float = 0.0
    max_abs_effect: float = 4.0
    contrast_weight: float = 1.0
    background_weight: float = 0.1

    def __post_init__(self) -> None:
        if min(self.feature_size, self.projection_size, self.hidden_size) <= 0:
            raise ValueError("TOD dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("TOD dropout must be in [0,1)")
        if self.max_abs_effect <= 0.0:
            raise ValueError("TOD effect bound must be positive")
        if self.contrast_weight < 0.0 or self.background_weight < 0.0:
            raise ValueError("TOD loss weights must be non-negative")


class TwinEffectDistiller(nn.Module):
    """Predict both PCSE potential changes from the original view."""

    _NUMERIC_FEATURES = 10

    def __init__(self, config: TwinEffectConfig) -> None:
        super().__init__()
        self.config = config
        width = config.projection_size
        self.response_projection = nn.Linear(config.feature_size, width)
        self.visual_projection = nn.Linear(config.feature_size, width)
        input_size = width * 6 + self._NUMERIC_FEATURES
        self.shared_norm = nn.LayerNorm(input_size)
        self.shared_trunk = nn.Sequential(
            nn.Linear(input_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
        )
        self.assigned_head = nn.Linear(config.hidden_size, 1)
        self.control_head = nn.Linear(config.hidden_size, 1)
        nn.init.zeros_(self.assigned_head.weight)
        nn.init.zeros_(self.assigned_head.bias)
        nn.init.zeros_(self.control_head.weight)
        nn.init.zeros_(self.control_head.bias)

    def forward(
        self,
        word_features: Tensor,
        visual_features: Tensor,
        candidates: Tensor,
        observed: SpanScores,
    ) -> TwinEffects:
        if word_features.ndim != 2 or visual_features.shape != word_features.shape:
            raise ValueError("TOD features must be matching [words,width] tensors")
        words, feature_size = word_features.shape
        if feature_size != self.config.feature_size:
            raise ValueError("TOD feature width differs from configuration")
        parameter = self.response_projection.weight
        if (
            word_features.device != parameter.device
            or visual_features.device != parameter.device
        ):
            raise ValueError("TOD features and module must share one device")
        rows = validate_candidates(candidates, words).to(parameter.device)
        count = rows.shape[0]
        observed_values = (
            observed.existence_logits,
            observed.quality_logits,
            observed.energies,
        )
        if any(value.shape != (count,) for value in observed_values):
            raise ValueError("Observed span scores do not match TOD candidates")
        if any(value.device != parameter.device for value in observed_values):
            raise ValueError("Observed scores and TOD module must share one device")
        if count == 0:
            empty = word_features.new_empty((0,), dtype=parameter.dtype)
            return TwinEffects(empty, empty)

        dtype = parameter.dtype
        word_features = word_features.to(dtype=dtype)
        visual_features = visual_features.to(dtype=dtype)
        starts, ends = rows[:, 0], rows[:, 1]
        lengths = (ends - starts).to(dtype)

        def span_mean(values: Tensor) -> Tensor:
            prefix = F.pad(values.cumsum(dim=0), (0, 0, 1, 0))
            return (prefix[ends] - prefix[starts]) / lengths[:, None]

        response = (
            self.response_projection(word_features[starts]),
            self.response_projection(word_features[ends - 1]),
            self.response_projection(span_mean(word_features)),
        )
        visual = (
            self.visual_projection(visual_features[starts]),
            self.visual_projection(visual_features[ends - 1]),
            self.visual_projection(span_mean(visual_features)),
        )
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
        numeric = torch.cat(
            (
                geometry,
                source,
                rows[:, 3, None].to(dtype),
                *(value.to(dtype=dtype)[:, None] for value in observed_values),
            ),
            dim=-1,
        )
        if numeric.shape != (count, self._NUMERIC_FEATURES):
            raise RuntimeError("Unexpected TOD feature width")
        representation = self.shared_norm(
            torch.cat((*response, *visual, numeric), dim=-1)
        )
        hidden = self.shared_trunk(representation)
        bound = float(self.config.max_abs_effect)
        assigned = bound * torch.tanh(self.assigned_head(hidden).squeeze(-1) / bound)
        control = bound * torch.tanh(self.control_head(hidden).squeeze(-1) / bound)
        if not torch.isfinite(assigned).all() or not torch.isfinite(control).all():
            raise FloatingPointError("TOD emitted non-finite effects")
        return TwinEffects(assigned, control)


def tod_loss(
    prediction: TwinEffects,
    teacher: TwinEffects,
    candidates: Tensor,
    anchor: tuple[int, int],
    *,
    pair_quality: float,
    config: TwinEffectConfig,
) -> dict[str, Tensor]:
    """Distill both arms and their contrast with an attribution abstention band."""

    shape = prediction.assigned.shape
    if any(
        value.shape != shape
        for value in (prediction.control, teacher.assigned, teacher.control)
    ):
        raise ValueError("TOD prediction and teacher vectors differ")
    if not 0.0 <= pair_quality <= 1.0:
        raise ValueError("PCSE pair quality must be in [0,1]")
    start, end = map(int, anchor)
    if start < 0 or end <= start:
        raise ValueError("TOD anchor is invalid")
    overlap = candidate_iou_matrix(candidates, [(start, end)])[:, 0].to(
        prediction.assigned.device
    )
    assigned_set = overlap.ge(0.5)
    if not assigned_set.any():
        raise ValueError("TOD pair has no aligned candidate")
    background_set = overlap.eq(0.0)
    quality = prediction.assigned.new_tensor(float(pair_quality))
    assigned = quality * F.smooth_l1_loss(
        prediction.assigned[assigned_set],
        teacher.assigned.detach()[assigned_set],
    )
    control = quality * F.smooth_l1_loss(
        prediction.control[assigned_set],
        teacher.control.detach()[assigned_set],
    )
    contrast = quality * F.smooth_l1_loss(
        prediction.contrast[assigned_set],
        teacher.contrast.detach()[assigned_set],
    )
    if background_set.any():
        background = 0.5 * (
            F.smooth_l1_loss(
                prediction.assigned[background_set],
                torch.zeros_like(prediction.assigned[background_set]),
            )
            + F.smooth_l1_loss(
                prediction.control[background_set],
                torch.zeros_like(prediction.control[background_set]),
            )
        )
    else:
        background = prediction.assigned.sum() * 0.0
    total = (
        assigned
        + control
        + float(config.contrast_weight) * contrast
        + float(config.background_weight) * background
    )
    if not torch.isfinite(total):
        raise FloatingPointError("TOD loss is non-finite")
    return {
        "total": total,
        "assigned": assigned,
        "control": control,
        "contrast": contrast,
        "background": background,
        "aligned_candidates": assigned_set.sum().to(prediction.assigned.dtype),
    }


__all__ = ["TwinEffectConfig", "TwinEffectDistiller", "tod_loss"]
