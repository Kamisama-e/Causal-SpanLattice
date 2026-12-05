from __future__ import annotations

import torch

from causal_span_lattice.config import CSLConfig, OptimizationConfig
from causal_span_lattice.data import CarrierView, FeatureRecord
from causal_span_lattice.ecli import ECLIConfig
from causal_span_lattice.span_scorer import SpanLatticeConfig
from causal_span_lattice.tod import TwinEffectConfig


def make_view(seed: int, *, words: int = 6, feature_size: int = 8) -> CarrierView:
    generator = torch.Generator().manual_seed(seed)
    return CarrierView(
        word_features=torch.randn(words, feature_size, generator=generator),
        visual_features=torch.randn(words, feature_size, generator=generator),
        carrier_logits=torch.randn(words, 5, generator=generator),
        start_logits=torch.randn(words, generator=generator),
        end_logits=torch.randn(words, generator=generator),
    )


def make_record(*, paired: bool = True, sample_id: str = "sample-1") -> FeatureRecord:
    labels = torch.tensor([0, 1, 3, 0, 4, 0], dtype=torch.long)
    return FeatureRecord(
        sample_id=sample_id,
        response="A red object is near trees.",
        original=make_view(1),
        carrier_labels=labels,
        gold_labels=torch.tensor([0, 4, 0, 0, 4, 0], dtype=torch.long),
        assigned=make_view(2) if paired else None,
        control=make_view(3) if paired else None,
        anchor=(1, 3) if paired else None,
        pair_quality=0.8 if paired else None,
        subset="toy",
    )


def small_config() -> CSLConfig:
    return CSLConfig(
        seed=17,
        device="cpu",
        max_span_length=3,
        boundary_radius=1,
        scorer=SpanLatticeConfig(
            feature_size=8,
            projection_size=4,
            hidden_size=8,
            minimum_negatives=2,
            hard_negative_ratio=2,
        ),
        distiller=TwinEffectConfig(
            feature_size=8,
            projection_size=4,
            hidden_size=8,
        ),
        ecli=ECLIConfig(
            threshold=0.0,
            exact_candidate_bonus=0.5,
            minimum_negatives=2,
            hard_negative_ratio=2,
        ),
        optimization=OptimizationConfig(
            scorer_epochs=1,
            distiller_epochs=1,
            calibrator_epochs=1,
            learning_rate=1e-3,
            gradient_accumulation=1,
        ),
    )
