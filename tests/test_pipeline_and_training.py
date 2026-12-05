from __future__ import annotations

import torch
from conftest import make_record, small_config

from causal_span_lattice.config import build_model
from causal_span_lattice.training import train_csl


def test_original_view_pipeline_emits_exact_copies() -> None:
    config = small_config()
    model = build_model(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.scorer.existence_head.bias.fill_(2.0)
        model.calibrator.set_effect_scale(1.0)
    record = make_record(paired=False)
    prediction = model.predict(record)
    assert prediction.sample_id == record.sample_id
    assert (
        prediction.tagged_response.replace("<hallucination>", "").replace(
            "</hallucination>", ""
        )
        == record.response
    )
    assert all(
        left[1] <= right[0]
        for left, right in zip(prediction.spans, prediction.spans[1:], strict=False)
    )


def test_complete_staged_training_smoke() -> None:
    config = small_config()
    records = [make_record(sample_id="one"), make_record(sample_id="two")]
    model, summary = train_csl(records, config, device=torch.device("cpu"))
    assert summary["method"] == "Causal-SpanLattice"
    assert summary["scorer"]["updates"] > 0
    assert summary["tod"]["updates"] > 0
    assert summary["ecli"]["causal_updates"] > 0
    assert bool(model.calibrator.effect_scale_fitted.item())
