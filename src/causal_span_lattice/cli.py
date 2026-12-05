"""Command-line entry points for training, evaluation, demo, and PCSE views."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from PIL import Image

from .candidates import labels_to_spans
from .config import build_model, load_config, resolve_device
from .data import CarrierView, FeatureDataset, FeatureRecord
from .io import load_checkpoint, save_checkpoint, write_json_atomic, write_jsonl_atomic
from .metrics import render_tagged_response, score_spans, score_tagged_response
from .pcse import build_pcse_pair
from .training import train_csl


def _device_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)


def _config_path(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Configuration does not exist: {value}")
    return path


def _training_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Causal-SpanLattice")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=_config_path, default=Path("configs/csl.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    _device_argument(parser)
    return parser


def train_main(argv: Sequence[str] | None = None) -> int:
    args = _training_parser().parse_args(argv)
    config = load_config(args.config)
    device = resolve_device(args.device or config.device)
    dataset = FeatureDataset(args.manifest)
    model, summary = train_csl(dataset, config, device=device)
    save_checkpoint(model, config, args.output)
    write_json_atomic(args.output.with_suffix(".summary.json"), summary)
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "method": "Causal-SpanLattice",
                "checkpoint": args.output.name,
                "device": str(device),
                "records": len(dataset),
            },
            sort_keys=True,
        )
    )
    return 0


def _evaluation_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Causal-SpanLattice")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    _device_argument(parser)
    return parser


def _metrics_for_dataset(
    dataset: FeatureDataset,
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    labeled = [
        (record, row)
        for record, row in zip(dataset, predictions, strict=True)
        if record.gold_labels is not None
    ]
    result: dict[str, Any] = {
        "examples": len(dataset),
        "labeled_examples": len(labeled),
        "method": "Causal-SpanLattice",
    }
    if not labeled:
        result["status"] = "PREDICTIONS_ONLY"
        result["metrics"] = None
        return result

    scores = []
    tagged_scores = []
    true_positives = predicted_count = gold_count = 0
    subset_scores: dict[str, list[float]] = {}
    for record, row in labeled:
        assert record.gold_labels is not None
        predicted = [tuple(map(int, span)) for span in row["spans"]]
        gold = labels_to_spans(record.gold_labels, strict=True)
        score = score_spans(predicted, gold)
        scores.append(score)
        true_positives += score.true_positives
        predicted_count += score.predicted_spans
        gold_count += score.gold_spans
        gold_tagged = render_tagged_response(record.response, gold)
        tagged = score_tagged_response(gold_tagged, str(row["tagged_response"]))
        tagged_scores.append(tagged)
        if record.subset is not None:
            subset_scores.setdefault(record.subset, []).append(score.f1)
    precision = true_positives / predicted_count if predicted_count else 0.0
    recall = true_positives / gold_count if gold_count else 0.0
    denominator = precision + recall
    micro_f1 = 2.0 * precision * recall / denominator if denominator else 0.0
    result["status"] = "SCORED"
    result["metrics"] = {
        "raw_iou_precision": precision,
        "raw_iou_recall": recall,
        "raw_iou_f1": micro_f1,
        "macro_raw_iou_f1": float(np.mean([score.f1 for score in scores])),
        "macro_f1m": float(np.mean([score.f1m for score in tagged_scores])),
        "macro_tagged_f1_iou": float(
            np.mean([score.f1_iou for score in tagged_scores])
        ),
        "true_positives": true_positives,
        "predicted_spans": predicted_count,
        "gold_spans": gold_count,
        "subset_macro_raw_iou_f1": {
            subset: float(np.mean(values))
            for subset, values in sorted(subset_scores.items())
        },
    }
    return result


def evaluate_main(argv: Sequence[str] | None = None) -> int:
    args = _evaluation_parser().parse_args(argv)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")
    device = resolve_device(args.device or "auto")
    dataset = FeatureDataset(args.manifest)
    model, _ = load_checkpoint(args.checkpoint, device=device)
    if dataset.feature_size != model.scorer.config.feature_size:
        raise ValueError("Evaluation feature width differs from checkpoint")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"
    if prediction_path.exists() or metrics_path.exists():
        raise FileExistsError("Evaluation output already contains CSL artifacts")
    rows: list[dict[str, Any]] = []
    for record in dataset:
        prediction = model.predict(record)
        rows.append(
            {
                "sample_id": prediction.sample_id,
                "subset": record.subset,
                "spans": [list(span) for span in prediction.spans],
                "tagged_response": prediction.tagged_response,
            }
        )
    write_jsonl_atomic(prediction_path, rows)
    metrics = _metrics_for_dataset(dataset, rows)
    metrics["device"] = str(device)
    write_json_atomic(metrics_path, metrics)
    print(
        json.dumps(
            {"status": metrics["status"], "output_dir": output_dir.name}, sort_keys=True
        )
    )
    return 0


def _synthetic_record(feature_size: int) -> FeatureRecord:
    response = "A red object is near the tree."
    words = len(response.split())
    generator = torch.Generator().manual_seed(17)
    features = torch.randn(words, feature_size, generator=generator)
    visual = torch.randn(words, feature_size, generator=generator)
    carrier_logits = torch.randn(words, 5, generator=generator)
    start_logits = torch.randn(words, generator=generator)
    end_logits = torch.randn(words, generator=generator)
    labels = torch.tensor([0, 1, 3, 0, 4, 0, 0], dtype=torch.long)
    view = CarrierView(
        features,
        visual,
        carrier_logits,
        start_logits,
        end_logits,
    )
    return FeatureRecord(
        sample_id="demo-0001",
        response=response,
        original=view,
        carrier_labels=labels,
        gold_labels=labels,
    )


def demo_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the self-contained CSL smoke demo"
    )
    parser.add_argument("--config", type=_config_path, default=Path("configs/csl.yaml"))
    _device_argument(parser)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    device = resolve_device(args.device or "cpu")
    model = build_model(config).to(device)
    # Neutral deterministic demo parameters make a candidate visibly active.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.scorer.existence_head.bias.fill_(3.0)
        model.calibrator.set_effect_scale(1.0)
    record = _synthetic_record(config.scorer.feature_size).to(device)
    prediction = model.predict(record)
    print(
        json.dumps(
            {
                "status": "SMOKE_COMPLETE",
                "method": "Causal-SpanLattice",
                "sample_id": prediction.sample_id,
                "spans": [list(span) for span in prediction.spans],
                "tagged_response": prediction.tagged_response,
                "device": str(device),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _safe_input_path(root: Path, value: str) -> Path:
    relative = PurePosixPath(value.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Input image path must be relative")
    path = root.joinpath(*relative.parts)
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("Input image path escapes the manifest directory") from error
    if not path.is_file():
        raise FileNotFoundError("Input image is missing")
    return path


def prepare_pairs_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare sanitized PCSE image pairs")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve()
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Pair output directory is not empty")
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError(f"Pair manifest line {line_number} is not an object")
        required = {"sample_id", "image", "evidence_boxes", "anchor"}
        if required.difference(payload):
            raise ValueError(f"Pair manifest line {line_number} is incomplete")
        boxes = payload["evidence_boxes"]
        if not isinstance(boxes, list) or len(boxes) != 1:
            raise ValueError("Each PCSE row must contain exactly one support box")
        image_path = _safe_input_path(manifest.parent, str(payload["image"]))
        with Image.open(image_path) as source:
            pair = build_pcse_pair(
                source,
                boxes[0],
                str(payload["sample_id"]),
                localizer_confidence=float(payload.get("localizer_confidence", 1.0)),
                seed=args.seed,
            )
            filename = hashlib.sha256(str(payload["sample_id"]).encode()).hexdigest()[
                :16
            ]
            assigned_name = f"{filename}.assigned.png"
            control_name = f"{filename}.control.png"
            pair.assigned_image.save(output_dir / "images" / assigned_name)
            pair.control_image.save(output_dir / "images" / control_name)
        rows.append(
            {
                "sample_id": str(payload["sample_id"]),
                "original_image": str(payload["image"]).replace("\\", "/"),
                "assigned_image": f"images/{assigned_name}",
                "control_image": f"images/{control_name}",
                "anchor": [int(value) for value in payload["anchor"]],
                "pair_quality": pair.quality,
                "match_cost": pair.match_cost,
            }
        )
    if not rows:
        raise ValueError("Pair manifest is empty")
    write_jsonl_atomic(output_dir / "pairs.jsonl", rows)
    write_json_atomic(
        output_dir / "manifest.json",
        {
            "method": "Causal-SpanLattice",
            "component": "PCSE",
            "seed": args.seed,
            "rows": len(rows),
        },
    )
    print(json.dumps({"status": "COMPLETE", "rows": len(rows)}, sort_keys=True))
    return 0


__all__ = ["demo_main", "evaluate_main", "prepare_pairs_main", "train_main"]
