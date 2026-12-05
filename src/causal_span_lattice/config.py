"""Strict configuration loading and model construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from .ecli import ECLICalibrator, ECLIConfig
from .pipeline import CausalSpanLattice
from .span_scorer import SpanLatticeConfig, SpanLatticeScorer
from .tod import TwinEffectConfig, TwinEffectDistiller


@dataclass(frozen=True)
class OptimizationConfig:
    scorer_epochs: int = 5
    distiller_epochs: int = 1
    calibrator_epochs: int = 2
    learning_rate: float = 1e-3
    scorer_learning_rate: float | None = None
    distiller_learning_rate: float | None = 3e-4
    calibrator_learning_rate: float | None = 2e-2
    cosine_schedule: bool = True
    weight_decay: float = 1e-2
    gradient_accumulation: int = 8
    gradient_clip: float = 1.0

    @property
    def resolved_scorer_lr(self) -> float:
        return (
            float(self.scorer_learning_rate)
            if self.scorer_learning_rate is not None
            else float(self.learning_rate)
        )

    @property
    def resolved_distiller_lr(self) -> float:
        return (
            float(self.distiller_learning_rate)
            if self.distiller_learning_rate is not None
            else float(self.learning_rate)
        )

    @property
    def resolved_calibrator_lr(self) -> float:
        return (
            float(self.calibrator_learning_rate)
            if self.calibrator_learning_rate is not None
            else float(self.learning_rate)
        )

    def __post_init__(self) -> None:
        integers = (
            self.scorer_epochs,
            self.distiller_epochs,
            self.calibrator_epochs,
            self.gradient_accumulation,
        )
        if min(integers) <= 0:
            raise ValueError("Optimization epochs and accumulation must be positive")
        lrs = (
            self.learning_rate,
            self.resolved_scorer_lr,
            self.resolved_distiller_lr,
            self.resolved_calibrator_lr,
        )
        if (
            min(lrs) <= 0.0
            or self.weight_decay < 0.0
            or self.gradient_clip <= 0.0
        ):
            raise ValueError("Optimization scales are invalid")


@dataclass(frozen=True)
class CSLConfig:
    seed: int
    device: str
    max_span_length: int
    boundary_radius: int
    scorer: SpanLatticeConfig
    distiller: TwinEffectConfig
    ecli: ECLIConfig
    optimization: OptimizationConfig

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Device must be auto, cpu, or cuda")
        if self.max_span_length <= 0 or self.boundary_radius < 0:
            raise ValueError("Candidate-lattice bounds are invalid")
        if self.scorer.feature_size != self.distiller.feature_size:
            raise ValueError("Scorer and TOD feature widths differ")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CSLConfig:
        required = {
            "seed",
            "device",
            "max_span_length",
            "boundary_radius",
            "scorer",
            "distiller",
            "ecli",
            "optimization",
        }
        if set(payload) != required:
            raise ValueError("Serialized CSL configuration keys differ")
        return cls(
            seed=int(payload["seed"]),
            device=str(payload["device"]),
            max_span_length=int(payload["max_span_length"]),
            boundary_radius=int(payload["boundary_radius"]),
            scorer=SpanLatticeConfig(**dict(payload["scorer"])),
            distiller=TwinEffectConfig(**dict(payload["distiller"])),
            ecli=ECLIConfig(**dict(payload["ecli"])),
            optimization=OptimizationConfig(**dict(payload["optimization"])),
        )


def _mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise TypeError(f"Configuration section {key!r} must be a mapping")
    return value


def load_config(path: Path) -> CSLConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("CSL configuration must be a mapping")
    expected = {"seed", "device", "model", "optimization", "objective", "ecli"}
    if set(payload) != expected:
        raise ValueError(f"Configuration keys differ: expected {sorted(expected)}")
    model = _mapping(payload, "model")
    objective = _mapping(payload, "objective")
    ecli = _mapping(payload, "ecli")
    optimization = dict(_mapping(payload, "optimization"))
    base_model_keys = {
        "feature_size",
        "span_projection_size",
        "effect_projection_size",
        "hidden_size",
        "max_span_length",
        "boundary_radius",
        "max_abs_effect",
    }
    allowed_dropout_keys = {"dropout", "scorer_dropout", "distiller_dropout"}
    objective_keys = {
        "hard_negative_ratio",
        "minimum_negatives",
        "quality_weight",
        "ranking_weight",
        "boundary_weight",
        "contrast_weight",
        "background_weight",
    }
    ecli_keys = {
        "effect_quantile",
        "minimum_effect_scale",
        "temperature",
        "threshold",
        "exact_candidate_bonus",
    }
    model_extra = set(model) - base_model_keys
    if (
        not base_model_keys.issubset(model)
        or not model_extra
        or not model_extra.issubset(allowed_dropout_keys)
        or set(objective) != objective_keys
        or set(ecli) != ecli_keys
    ):
        raise ValueError("Model, objective, or ECLI configuration keys differ")
    scorer_dropout = float(model.get("scorer_dropout", model.get("dropout", 0.1)))
    distiller_dropout = float(model.get("distiller_dropout", model.get("dropout", 0.0)))
    if "learning_rate" in optimization:
        base_lr = float(optimization["learning_rate"])
        optimization.setdefault("scorer_learning_rate", base_lr)
        optimization.setdefault("distiller_learning_rate", base_lr)
        optimization.setdefault("calibrator_learning_rate", base_lr)
    else:
        optimization.setdefault(
            "learning_rate",
            float(optimization.get("scorer_learning_rate", 1e-3)),
        )
    scorer = SpanLatticeConfig(
        feature_size=int(model["feature_size"]),
        projection_size=int(model["span_projection_size"]),
        hidden_size=int(model["hidden_size"]),
        dropout=scorer_dropout,
        hard_negative_ratio=int(objective["hard_negative_ratio"]),
        minimum_negatives=int(objective["minimum_negatives"]),
        quality_weight=float(objective["quality_weight"]),
        ranking_weight=float(objective["ranking_weight"]),
        boundary_weight=float(objective["boundary_weight"]),
    )
    distiller = TwinEffectConfig(
        feature_size=int(model["feature_size"]),
        projection_size=int(model["effect_projection_size"]),
        hidden_size=int(model["hidden_size"]),
        dropout=distiller_dropout,
        max_abs_effect=float(model["max_abs_effect"]),
        contrast_weight=float(objective["contrast_weight"]),
        background_weight=float(objective["background_weight"]),
    )
    ecli_config = ECLIConfig(
        temperature=float(ecli["temperature"]),
        effect_quantile=float(ecli["effect_quantile"]),
        minimum_effect_scale=float(ecli["minimum_effect_scale"]),
        threshold=float(ecli["threshold"]),
        exact_candidate_bonus=float(ecli["exact_candidate_bonus"]),
        hard_negative_ratio=int(objective["hard_negative_ratio"]),
        minimum_negatives=int(objective["minimum_negatives"]),
        ranking_weight=float(objective["ranking_weight"]),
        boundary_weight=float(objective["boundary_weight"]),
    )
    return CSLConfig(
        seed=int(payload["seed"]),
        device=str(payload["device"]),
        max_span_length=int(model["max_span_length"]),
        boundary_radius=int(model["boundary_radius"]),
        scorer=scorer,
        distiller=distiller,
        ecli=ecli_config,
        optimization=OptimizationConfig(**optimization),
    )


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def build_model(config: CSLConfig) -> CausalSpanLattice:
    return CausalSpanLattice(
        SpanLatticeScorer(config.scorer),
        TwinEffectDistiller(config.distiller),
        ECLICalibrator(config.ecli),
        max_span_length=config.max_span_length,
        boundary_radius=config.boundary_radius,
    )


__all__ = [
    "CSLConfig",
    "OptimizationConfig",
    "build_model",
    "load_config",
    "resolve_device",
]
