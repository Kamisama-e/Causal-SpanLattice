"""Effect-Normalized Causal Lattice Inference (ECLI)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .candidates import candidate_targets


@dataclass(frozen=True)
class ECLIConfig:
    temperature: float = 1.0
    effect_quantile: float = 0.75
    minimum_effect_scale: float = 1e-3
    threshold: float = 2.0
    exact_candidate_bonus: float = 2.0
    hard_negative_ratio: int = 4
    minimum_negatives: int = 64
    ranking_weight: float = 0.25
    boundary_weight: float = 0.25
    ranking_margin: float = 0.5

    def __post_init__(self) -> None:
        if self.temperature <= 0.0 or self.minimum_effect_scale <= 0.0:
            raise ValueError("ECLI scales must be positive")
        if not 0.0 < self.effect_quantile <= 1.0:
            raise ValueError("ECLI effect quantile must be in (0,1]")
        if self.exact_candidate_bonus < 0.0:
            raise ValueError("ECLI exact-candidate bonus must be non-negative")
        if self.hard_negative_ratio <= 0 or self.minimum_negatives <= 0:
            raise ValueError("ECLI hard-negative budgets must be positive")


class ECLICalibrator(nn.Module):
    """Map observational energy and predicted PCSE onto decoder scale."""

    def __init__(self, config: ECLIConfig, *, initial_beta: float = 1.0) -> None:
        super().__init__()
        if initial_beta <= 0.0 or not math.isfinite(initial_beta):
            raise ValueError("Initial ECLI beta must be positive")
        self.config = config
        self.log_alpha = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))
        self.raw_beta = nn.Parameter(torch.tensor(math.log(math.expm1(initial_beta))))
        self.register_buffer("effect_scale", torch.ones(()))
        self.register_buffer("effect_scale_fitted", torch.zeros((), dtype=torch.bool))

    @property
    def alpha(self) -> Tensor:
        return self.log_alpha.exp()

    @property
    def beta(self) -> Tensor:
        return F.softplus(self.raw_beta)

    def set_effect_scale(self, value: float) -> None:
        if value < 0.0 or not math.isfinite(value):
            raise ValueError("ECLI effect scale must be finite and non-negative")
        self.effect_scale.fill_(max(value, self.config.minimum_effect_scale))
        self.effect_scale_fitted.fill_(True)

    def normalized_effect(self, effect: Tensor) -> Tensor:
        if not bool(self.effect_scale_fitted.item()):
            raise RuntimeError("ECLI effect scale has not been fitted")
        if not torch.isfinite(effect).all():
            raise ValueError("ECLI effect must be finite")
        denominator = self.effect_scale * float(self.config.temperature)
        return torch.tanh(effect / denominator)

    def forward(self, observed_energy: Tensor, effect: Tensor | None = None) -> Tensor:
        if observed_energy.ndim != 1 or not torch.isfinite(observed_energy).all():
            raise ValueError("Observed energy must be a finite vector")
        energy = self.alpha * observed_energy + self.bias
        if effect is not None:
            if effect.shape != observed_energy.shape:
                raise ValueError("ECLI effect and observed energy differ")
            energy = energy - self.beta * self.normalized_effect(effect)
        if not torch.isfinite(energy).all():
            raise FloatingPointError("ECLI emitted non-finite energy")
        return energy


def fit_shared_effect_scale(effects: Tensor, config: ECLIConfig) -> float:
    """Fit one label-free robust scale from original-view training effects."""

    if effects.ndim != 1 or not effects.numel() or not torch.isfinite(effects).all():
        raise ValueError("Effect-scale fitting requires a finite non-empty vector")
    value = float(
        torch.quantile(effects.detach().float().abs(), config.effect_quantile).cpu()
    )
    return max(value, config.minimum_effect_scale)


def decoder_energy_loss(
    energy: Tensor,
    candidates: Tensor,
    gold_labels: Sequence[int] | Tensor,
    config: ECLIConfig,
) -> dict[str, Tensor]:
    """Fit exactly the energy consumed by the global interval decoder."""

    if energy.shape != (candidates.shape[0],) or not torch.isfinite(energy).all():
        raise ValueError("ECLI energies and candidates differ")
    targets_cpu, matrix_cpu = candidate_targets(candidates, gold_labels)
    targets = targets_cpu.to(device=energy.device, dtype=energy.dtype)
    matrix = matrix_cpu.to(device=energy.device, dtype=energy.dtype)
    exact = candidates[:, 3].to(device=energy.device, dtype=energy.dtype)
    decision = (
        energy - float(config.threshold) + float(config.exact_candidate_bonus) * exact
    )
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
        selected[indices[decision.detach()[indices].topk(budget).indices]] = True
    if not selected.any():
        raise ValueError("ECLI loss selected no candidates")
    soft_targets = torch.where(positive, 0.5 + 0.5 * targets, 0.5 * targets)
    existence = F.binary_cross_entropy_with_logits(
        decision[selected], soft_targets[selected]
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
                    + decision[invalid].max()
                    - decision[valid].max()
                )
            )
        pool = overlaps.nonzero(as_tuple=False).flatten()
        target_index = matrix[:, gold_index].argmax()
        local_target = (pool == target_index).nonzero(as_tuple=False).flatten()
        if local_target.numel() != 1:
            raise RuntimeError("Best ECLI boundary is absent from its pool")
        boundary_terms.append(F.cross_entropy(decision[pool][None], local_target))
    zero = decision.sum() * 0.0
    ranking = torch.stack(ranking_terms).mean() if ranking_terms else zero
    boundary = torch.stack(boundary_terms).mean() if boundary_terms else zero
    total = (
        existence
        + float(config.ranking_weight) * ranking
        + float(config.boundary_weight) * boundary
    )
    if not torch.isfinite(total):
        raise FloatingPointError("ECLI loss is non-finite")
    return {
        "total": total,
        "existence": existence,
        "ranking": ranking,
        "boundary": boundary,
        "positive_candidates": positive.sum().to(energy.dtype),
        "selected_candidates": selected.sum().to(energy.dtype),
    }


__all__ = [
    "ECLIConfig",
    "ECLICalibrator",
    "decoder_energy_loss",
    "fit_shared_effect_scale",
]
