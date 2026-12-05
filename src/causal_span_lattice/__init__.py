"""Causal-SpanLattice reference implementation."""

from .candidates import (
    B_LABEL,
    E_LABEL,
    I_LABEL,
    O_LABEL,
    S_LABEL,
    CandidateSource,
    generate_span_candidates,
    labels_to_spans,
)
from .config import CSLConfig, build_model, load_config
from .decoder import decode_span_lattice
from .ecli import ECLICalibrator, ECLIConfig
from .pcse import aligned_pcse_teacher, paired_span_effect
from .pipeline import CausalSpanLattice
from .span_scorer import SpanLatticeConfig, SpanLatticeScorer, SpanScores
from .tod import TwinEffectConfig, TwinEffectDistiller

__version__ = "1.0.0"

__all__ = [
    "B_LABEL",
    "CSLConfig",
    "CandidateSource",
    "CausalSpanLattice",
    "ECLIConfig",
    "E_LABEL",
    "ECLICalibrator",
    "I_LABEL",
    "O_LABEL",
    "S_LABEL",
    "SpanLatticeConfig",
    "SpanLatticeScorer",
    "SpanScores",
    "TwinEffectConfig",
    "TwinEffectDistiller",
    "aligned_pcse_teacher",
    "build_model",
    "decode_span_lattice",
    "generate_span_candidates",
    "labels_to_spans",
    "load_config",
    "paired_span_effect",
]
