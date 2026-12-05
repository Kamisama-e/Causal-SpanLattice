"""Unified original-view Causal-SpanLattice inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .candidates import generate_span_candidates
from .data import FeatureRecord
from .decoder import decode_span_lattice
from .ecli import ECLICalibrator
from .metrics import render_tagged_response
from .pcse import TwinEffects
from .span_scorer import SpanLatticeScorer, SpanScores
from .tod import TwinEffectDistiller


@dataclass(frozen=True)
class CSLOutput:
    candidates: Tensor
    observed: SpanScores
    effects: TwinEffects
    energies: Tensor


@dataclass(frozen=True)
class CSLPrediction:
    sample_id: str
    spans: tuple[tuple[int, int], ...]
    tagged_response: str


class CausalSpanLattice(nn.Module):
    """CSL's scorer, TOD student, ECLI calibrator, and global decoder."""

    def __init__(
        self,
        scorer: SpanLatticeScorer,
        distiller: TwinEffectDistiller,
        calibrator: ECLICalibrator,
        *,
        max_span_length: int = 32,
        boundary_radius: int = 4,
    ) -> None:
        super().__init__()
        if max_span_length <= 0 or boundary_radius < 0:
            raise ValueError("Candidate lattice configuration is invalid")
        if scorer.config.feature_size != distiller.config.feature_size:
            raise ValueError("Scorer and TOD feature widths differ")
        self.scorer = scorer
        self.distiller = distiller
        self.calibrator = calibrator
        self.max_span_length = int(max_span_length)
        self.boundary_radius = int(boundary_radius)

    def forward(self, record: FeatureRecord) -> CSLOutput:
        """Run CSL from the unmodified view only."""

        candidates = generate_span_candidates(
            record.carrier_labels,
            max_span_length=self.max_span_length,
            boundary_radius=self.boundary_radius,
        )
        view = record.original
        observed = self.scorer(
            view.word_features,
            view.visual_features,
            view.carrier_logits,
            view.start_logits,
            view.end_logits,
            record.carrier_labels,
            candidates,
        )
        effects = self.distiller(
            view.word_features,
            view.visual_features,
            candidates,
            observed,
        )
        energies = self.calibrator(observed.energies, effects.contrast)
        return CSLOutput(candidates, observed, effects, energies)

    @torch.no_grad()
    def predict(self, record: FeatureRecord) -> CSLPrediction:
        self.eval()
        output = self(record)
        spans = decode_span_lattice(
            output.candidates,
            output.energies,
            threshold=self.calibrator.config.threshold,
            exact_candidate_bonus=self.calibrator.config.exact_candidate_bonus,
        )
        return CSLPrediction(
            sample_id=record.sample_id,
            spans=tuple(spans),
            tagged_response=render_tagged_response(record.response, spans),
        )


__all__ = ["CSLOutput", "CSLPrediction", "CausalSpanLattice"]
