"""Paper-aligned frozen staged fitting for CSL."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .candidates import generate_span_candidates
from .config import CSLConfig, build_model
from .data import CarrierView, FeatureRecord
from .ecli import decoder_energy_loss, fit_shared_effect_scale
from .pcse import aligned_pcse_teacher
from .pipeline import CausalSpanLattice
from .span_scorer import SpanScores, span_scorer_loss
from .tod import tod_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _candidates(record: FeatureRecord, config: CSLConfig) -> Tensor:
    return generate_span_candidates(
        record.carrier_labels,
        max_span_length=config.max_span_length,
        boundary_radius=config.boundary_radius,
    )


def _score_view(
    model: CausalSpanLattice,
    record: FeatureRecord,
    view: CarrierView,
    candidates: Tensor,
) -> SpanScores:
    return model.scorer(
        view.word_features,
        view.visual_features,
        view.carrier_logits,
        view.start_logits,
        view.end_logits,
        record.carrier_labels,
        candidates,
    )


def _optimizer_step(
    optimizer: torch.optim.Optimizer,
    parameters: Sequence[nn.Parameter],
    *,
    gradient_clip: float,
) -> float:
    norm = float(nn.utils.clip_grad_norm_(parameters, gradient_clip))
    if not np.isfinite(norm):
        raise FloatingPointError("Gradient norm is non-finite")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm


def _fit_scorer(
    model: CausalSpanLattice,
    records: Sequence[FeatureRecord],
    config: CSLConfig,
    device: torch.device,
) -> dict[str, Any]:
    trainable = [
        parameter for parameter in model.scorer.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.optimization.resolved_scorer_lr,
        weight_decay=config.optimization.weight_decay,
    )
    losses: list[float] = []
    updates = 0
    optimizer.zero_grad(set_to_none=True)
    model.scorer.train()
    for epoch in range(config.optimization.scorer_epochs):
        order = list(range(len(records)))
        random.Random(config.seed + epoch).shuffle(order)
        for offset, index in enumerate(order, start=1):
            record = records[index].to(device)
            if record.gold_labels is None:
                raise ValueError("Scorer training requires gold_labels on every record")
            candidates = _candidates(record, config)
            scores = _score_view(model, record, record.original, candidates)
            terms = span_scorer_loss(
                scores, candidates, record.gold_labels, config.scorer
            )
            (terms["total"] / config.optimization.gradient_accumulation).backward()
            losses.append(float(terms["total"].detach().cpu()))
            if offset % config.optimization.gradient_accumulation == 0 or offset == len(
                order
            ):
                _optimizer_step(
                    optimizer,
                    trainable,
                    gradient_clip=config.optimization.gradient_clip,
                )
                updates += 1
    model.scorer.eval()
    for parameter in model.scorer.parameters():
        parameter.requires_grad_(False)
    return {"updates": updates, "loss_first": losses[0], "loss_last": losses[-1]}


def _fit_distiller(
    model: CausalSpanLattice,
    records: Sequence[FeatureRecord],
    config: CSLConfig,
    device: torch.device,
) -> dict[str, Any]:
    paired = [record for record in records if record.has_pcse_pair]
    if not paired:
        raise ValueError("TOD training requires at least one aligned PCSE pair")
    if any(record.anchor is None or record.pair_quality is None for record in paired):
        raise ValueError("PCSE pairs require anchor and pair_quality")
    trainable = [
        parameter
        for parameter in model.distiller.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.optimization.resolved_distiller_lr,
        weight_decay=config.optimization.weight_decay,
    )
    total_steps = max(
        1,
        config.optimization.distiller_epochs
        * (
            (len(paired) + config.optimization.gradient_accumulation - 1)
            // config.optimization.gradient_accumulation
        ),
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
        if config.optimization.cosine_schedule
        else None
    )
    losses: list[float] = []
    updates = 0
    optimizer.zero_grad(set_to_none=True)
    model.distiller.train()
    for epoch in range(config.optimization.distiller_epochs):
        order = list(range(len(paired)))
        random.Random(config.seed + 100 + epoch).shuffle(order)
        for offset, index in enumerate(order, start=1):
            record = paired[index].to(device)
            assert record.assigned is not None and record.control is not None
            assert record.anchor is not None and record.pair_quality is not None
            candidates = _candidates(record, config)
            with torch.no_grad():
                original = _score_view(model, record, record.original, candidates)
                assigned = _score_view(model, record, record.assigned, candidates)
                control = _score_view(model, record, record.control, candidates)
                teacher = aligned_pcse_teacher(
                    original,
                    assigned,
                    control,
                    original_candidates=candidates,
                    assigned_candidates=candidates,
                    control_candidates=candidates,
                )
            prediction = model.distiller(
                record.original.word_features,
                record.original.visual_features,
                candidates,
                original,
            )
            terms = tod_loss(
                prediction,
                teacher,
                candidates,
                record.anchor,
                pair_quality=record.pair_quality,
                config=config.distiller,
            )
            (terms["total"] / config.optimization.gradient_accumulation).backward()
            losses.append(float(terms["total"].detach().cpu()))
            if offset % config.optimization.gradient_accumulation == 0 or offset == len(
                order
            ):
                _optimizer_step(
                    optimizer,
                    trainable,
                    gradient_clip=config.optimization.gradient_clip,
                )
                if scheduler is not None:
                    scheduler.step()
                updates += 1
    model.distiller.eval()
    for parameter in model.distiller.parameters():
        parameter.requires_grad_(False)
    return {
        "pairs": len(paired),
        "updates": updates,
        "loss_first": losses[0],
        "loss_last": losses[-1],
    }


@torch.no_grad()
def _original_state(
    model: CausalSpanLattice,
    record: FeatureRecord,
    config: CSLConfig,
) -> tuple[Tensor, SpanScores, Tensor]:
    candidates = _candidates(record, config)
    observed = _score_view(model, record, record.original, candidates)
    effects = model.distiller(
        record.original.word_features,
        record.original.visual_features,
        candidates,
        observed,
    ).contrast
    return candidates, observed, effects


def _fit_calibrator(
    model: CausalSpanLattice,
    records: Sequence[FeatureRecord],
    config: CSLConfig,
    device: torch.device,
) -> dict[str, Any]:
    if any(record.gold_labels is None for record in records):
        raise ValueError("ECLI fitting requires gold_labels on every record")
    calibrator = model.calibrator

    # Stage 1: fit alpha and bias with the causal path disabled.
    calibrator.log_alpha.requires_grad_(True)
    calibrator.bias.requires_grad_(True)
    calibrator.raw_beta.requires_grad_(False)
    observational = [calibrator.log_alpha, calibrator.bias]
    optimizer = torch.optim.Adam(
        observational, lr=config.optimization.resolved_calibrator_lr
    )
    optimizer.zero_grad(set_to_none=True)
    observational_losses: list[float] = []
    observational_updates = 0
    for epoch in range(config.optimization.calibrator_epochs):
        order = list(range(len(records)))
        random.Random(config.seed + 200 + epoch).shuffle(order)
        for offset, index in enumerate(order, start=1):
            record = records[index].to(device)
            candidates, observed, _ = _original_state(model, record, config)
            energy = calibrator(observed.energies)
            assert record.gold_labels is not None
            terms = decoder_energy_loss(
                energy, candidates, record.gold_labels, config.ecli
            )
            (terms["total"] / config.optimization.gradient_accumulation).backward()
            observational_losses.append(float(terms["total"].detach().cpu()))
            if offset % config.optimization.gradient_accumulation == 0 or offset == len(
                order
            ):
                _optimizer_step(
                    optimizer,
                    observational,
                    gradient_clip=config.optimization.gradient_clip,
                )
                observational_updates += 1

    # Stage 2: one label-free robust scale over all original-view effects.
    effects = []
    with torch.no_grad():
        for record in records:
            _, _, effect = _original_state(model, record.to(device), config)
            effects.append(effect.detach().cpu().float())
    effect_scale = fit_shared_effect_scale(torch.cat(effects), config.ecli)
    calibrator.set_effect_scale(effect_scale)

    # Stage 3: freeze alpha/bias and fit only beta.
    calibrator.log_alpha.requires_grad_(False)
    calibrator.bias.requires_grad_(False)
    calibrator.raw_beta.requires_grad_(True)
    causal = [calibrator.raw_beta]
    optimizer = torch.optim.Adam(
        causal, lr=config.optimization.resolved_calibrator_lr
    )
    optimizer.zero_grad(set_to_none=True)
    causal_losses: list[float] = []
    causal_updates = 0
    for epoch in range(config.optimization.calibrator_epochs):
        order = list(range(len(records)))
        random.Random(config.seed + 300 + epoch).shuffle(order)
        for offset, index in enumerate(order, start=1):
            record = records[index].to(device)
            candidates, observed, effect = _original_state(model, record, config)
            energy = calibrator(observed.energies, effect)
            assert record.gold_labels is not None
            terms = decoder_energy_loss(
                energy, candidates, record.gold_labels, config.ecli
            )
            (terms["total"] / config.optimization.gradient_accumulation).backward()
            causal_losses.append(float(terms["total"].detach().cpu()))
            if offset % config.optimization.gradient_accumulation == 0 or offset == len(
                order
            ):
                _optimizer_step(
                    optimizer,
                    causal,
                    gradient_clip=config.optimization.gradient_clip,
                )
                causal_updates += 1
    calibrator.raw_beta.requires_grad_(False)
    calibrator.eval()
    return {
        "observational_updates": observational_updates,
        "causal_updates": causal_updates,
        "observational_loss_last": observational_losses[-1],
        "causal_loss_last": causal_losses[-1],
        "alpha": float(calibrator.alpha.detach().cpu()),
        "bias": float(calibrator.bias.detach().cpu()),
        "beta": float(calibrator.beta.detach().cpu()),
        "effect_scale": effect_scale,
        "effect_candidates": sum(int(value.numel()) for value in effects),
    }


def train_csl(
    records: Sequence[FeatureRecord],
    config: CSLConfig,
    *,
    device: torch.device,
) -> tuple[CausalSpanLattice, dict[str, Any]]:
    if not records:
        raise ValueError("CSL training records are empty")
    if {record.original.feature_size for record in records} != {
        config.scorer.feature_size
    }:
        raise ValueError("Training feature width differs from CSL configuration")
    seed_everything(config.seed)
    model = build_model(config).to(device)
    summary = {
        "method": "Causal-SpanLattice",
        "records": len(records),
        "seed": config.seed,
        "scorer": _fit_scorer(model, records, config, device),
        "tod": _fit_distiller(model, records, config, device),
        "ecli": _fit_calibrator(model, records, config, device),
    }
    model.eval()
    return model, summary


__all__ = ["seed_everything", "train_csl"]
