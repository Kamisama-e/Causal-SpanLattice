from __future__ import annotations

import json

import numpy as np
import yaml
from conftest import make_record

from causal_span_lattice.cli import evaluate_main, train_main


def _write_artifact(path, record) -> None:
    np.savez_compressed(
        path,
        word_features=record.original.word_features.numpy(),
        visual_features=record.original.visual_features.numpy(),
        carrier_logits=record.original.carrier_logits.numpy(),
        start_logits=record.original.start_logits.numpy(),
        end_logits=record.original.end_logits.numpy(),
        carrier_labels=record.carrier_labels.numpy(),
        gold_labels=record.gold_labels.numpy(),
        assigned_word_features=record.assigned.word_features.numpy(),
        assigned_visual_features=record.assigned.visual_features.numpy(),
        assigned_carrier_logits=record.assigned.carrier_logits.numpy(),
        assigned_start_logits=record.assigned.start_logits.numpy(),
        assigned_end_logits=record.assigned.end_logits.numpy(),
        control_word_features=record.control.word_features.numpy(),
        control_visual_features=record.control.visual_features.numpy(),
        control_carrier_logits=record.control.carrier_logits.numpy(),
        control_start_logits=record.control.start_logits.numpy(),
        control_end_logits=record.control.end_logits.numpy(),
        anchor=np.asarray(record.anchor),
        pair_quality=np.asarray(record.pair_quality),
    )


def test_train_and_evaluate_entrypoints(tmp_path) -> None:
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    manifest_rows = []
    for index in range(2):
        record = make_record(sample_id=f"cli-{index}")
        artifact = records_dir / f"{index}.npz"
        _write_artifact(artifact, record)
        manifest_rows.append(
            {
                "sample_id": record.sample_id,
                "response": record.response,
                "artifact": f"records/{index}.npz",
                "subset": "toy",
            }
        )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in manifest_rows),
        encoding="utf-8",
    )
    config = tmp_path / "csl.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "seed": 17,
                "device": "cpu",
                "model": {
                    "feature_size": 8,
                    "span_projection_size": 4,
                    "effect_projection_size": 4,
                    "hidden_size": 8,
                    "dropout": 0.0,
                    "max_span_length": 3,
                    "boundary_radius": 1,
                    "max_abs_effect": 4.0,
                },
                "optimization": {
                    "scorer_epochs": 1,
                    "distiller_epochs": 1,
                    "calibrator_epochs": 1,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "gradient_accumulation": 1,
                    "gradient_clip": 1.0,
                },
                "objective": {
                    "hard_negative_ratio": 2,
                    "minimum_negatives": 2,
                    "quality_weight": 0.5,
                    "ranking_weight": 0.25,
                    "boundary_weight": 0.25,
                    "contrast_weight": 1.0,
                    "background_weight": 0.1,
                },
                "ecli": {
                    "effect_quantile": 0.75,
                    "minimum_effect_scale": 0.001,
                    "temperature": 1.0,
                    "threshold": 0.0,
                    "exact_candidate_bonus": 0.5,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "csl.pt"
    assert (
        train_main(
            [
                "--manifest",
                str(manifest),
                "--config",
                str(config),
                "--output",
                str(checkpoint),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    output_dir = tmp_path / "evaluation"
    assert (
        evaluate_main(
            [
                "--manifest",
                str(manifest),
                "--checkpoint",
                str(checkpoint),
                "--output-dir",
                str(output_dir),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "SCORED"
    assert metrics["examples"] == 2
