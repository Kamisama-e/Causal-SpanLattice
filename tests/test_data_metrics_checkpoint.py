from __future__ import annotations

import json

import numpy as np
import torch
from conftest import make_record, small_config

from causal_span_lattice.config import build_model
from causal_span_lattice.data import FeatureDataset
from causal_span_lattice.io import load_checkpoint, save_checkpoint
from causal_span_lattice.metrics import render_tagged_response, score_tagged_response


def test_tagged_rendering_preserves_raw_response() -> None:
    response = "One  red object, near a tree."
    prediction = render_tagged_response(response, [(1, 3)])
    assert prediction == "One  <hallucination>red object,</hallucination> near a tree."
    reference = render_tagged_response(response, [(1, 3)])
    score = score_tagged_response(reference, prediction)
    assert score.f1_iou == 1.0
    assert score.f1m == 1.0


def test_safe_npz_manifest_loading(tmp_path) -> None:
    record = make_record()
    artifact_dir = tmp_path / "records"
    artifact_dir.mkdir()
    artifact = artifact_dir / "one.npz"
    arrays = {
        "word_features": record.original.word_features.numpy(),
        "visual_features": record.original.visual_features.numpy(),
        "carrier_logits": record.original.carrier_logits.numpy(),
        "start_logits": record.original.start_logits.numpy(),
        "end_logits": record.original.end_logits.numpy(),
        "carrier_labels": record.carrier_labels.numpy(),
        "gold_labels": record.gold_labels.numpy(),
        "assigned_word_features": record.assigned.word_features.numpy(),
        "assigned_visual_features": record.assigned.visual_features.numpy(),
        "assigned_carrier_logits": record.assigned.carrier_logits.numpy(),
        "assigned_start_logits": record.assigned.start_logits.numpy(),
        "assigned_end_logits": record.assigned.end_logits.numpy(),
        "control_word_features": record.control.word_features.numpy(),
        "control_visual_features": record.control.visual_features.numpy(),
        "control_carrier_logits": record.control.carrier_logits.numpy(),
        "control_start_logits": record.control.start_logits.numpy(),
        "control_end_logits": record.control.end_logits.numpy(),
        "anchor": np.asarray(record.anchor),
        "pair_quality": np.asarray(record.pair_quality),
    }
    np.savez_compressed(artifact, **arrays)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "sample_id": record.sample_id,
                "response": record.response,
                "artifact": "records/one.npz",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = FeatureDataset(manifest)
    assert len(dataset) == 1
    assert dataset[0].has_pcse_pair
    assert dataset.feature_size == 8


def test_checkpoint_contains_no_workspace_path(tmp_path) -> None:
    config = small_config()
    model = build_model(config)
    model.calibrator.set_effect_scale(0.25)
    path = tmp_path / "csl.pt"
    save_checkpoint(model, config, path)
    restored, restored_config = load_checkpoint(path, device=torch.device("cpu"))
    assert restored_config == config
    assert str(tmp_path).encode() not in path.read_bytes()
    assert torch.equal(restored.calibrator.effect_scale, model.calibrator.effect_scale)
