from __future__ import annotations

import copy

import torch
from conftest import make_record, small_config

from causal_span_lattice.candidates import generate_span_candidates
from causal_span_lattice.ecli import ECLICalibrator, fit_shared_effect_scale
from causal_span_lattice.pcse import TwinEffects, aligned_pcse_teacher
from causal_span_lattice.span_scorer import SpanScores
from causal_span_lattice.tod import TwinEffectDistiller, tod_loss


def _scores(values: torch.Tensor) -> SpanScores:
    zeros = torch.zeros_like(values)
    return SpanScores(zeros, zeros, values)


def test_pcse_preserves_identity_and_cancels_original() -> None:
    candidates = torch.tensor([[0, 1, 0, 0], [1, 2, 2, 1]])
    original = _scores(torch.tensor([1.0, 2.0]))
    assigned = _scores(torch.tensor([2.5, 4.0]))
    control = _scores(torch.tensor([1.5, 1.0]))
    teacher = aligned_pcse_teacher(
        original,
        assigned,
        control,
        original_candidates=candidates,
        assigned_candidates=candidates.clone(),
        control_candidates=candidates.clone(),
    )
    assert torch.equal(teacher.assigned, torch.tensor([1.5, 2.0]))
    assert torch.equal(teacher.control, torch.tensor([0.5, -1.0]))
    assert torch.equal(teacher.contrast, assigned.energies - control.energies)


def test_tod_uses_one_shared_trunk_and_has_finite_gradients() -> None:
    config = small_config()
    record = make_record()
    candidates = generate_span_candidates(
        record.carrier_labels,
        max_span_length=config.max_span_length,
        boundary_radius=config.boundary_radius,
    )
    observed = _scores(torch.randn(len(candidates)))
    model = TwinEffectDistiller(config.distiller)
    prediction = model(
        record.original.word_features,
        record.original.visual_features,
        candidates,
        observed,
    )
    assert hasattr(model, "shared_norm")
    teacher = TwinEffects(
        prediction.assigned.detach().clone(),
        prediction.control.detach().clone(),
    )
    terms = tod_loss(
        prediction,
        teacher,
        candidates,
        (1, 3),
        pair_quality=0.8,
        config=config.distiller,
    )
    terms["total"].backward()
    assert torch.isfinite(terms["total"])
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_ecli_shared_scale_and_state_replay() -> None:
    config = small_config().ecli
    effects = torch.tensor([-0.1, 0.0, 0.2, 0.4])
    scale = fit_shared_effect_scale(effects, config)
    source = ECLICalibrator(config)
    source.set_effect_scale(scale)
    energy = torch.tensor([0.0, 1.0])
    effect = torch.tensor([0.01, -0.02])
    expected = source(energy, effect)
    restored = ECLICalibrator(config)
    restored.load_state_dict(copy.deepcopy(source.state_dict()))
    assert torch.equal(restored(energy, effect), expected)
    assert torch.equal(source(energy), source(energy, torch.zeros_like(energy)))
