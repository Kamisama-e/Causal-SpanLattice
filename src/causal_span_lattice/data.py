"""Safe, model-agnostic carrier artifact loading."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class CarrierView:
    word_features: Tensor
    visual_features: Tensor
    carrier_logits: Tensor
    start_logits: Tensor
    end_logits: Tensor

    @property
    def word_count(self) -> int:
        return int(self.word_features.shape[0])

    @property
    def feature_size(self) -> int:
        return int(self.word_features.shape[1])

    def to(self, device: torch.device | str) -> CarrierView:
        return CarrierView(
            word_features=self.word_features.to(device),
            visual_features=self.visual_features.to(device),
            carrier_logits=self.carrier_logits.to(device),
            start_logits=self.start_logits.to(device),
            end_logits=self.end_logits.to(device),
        )


@dataclass(frozen=True)
class FeatureRecord:
    sample_id: str
    response: str
    original: CarrierView
    carrier_labels: Tensor
    gold_labels: Tensor | None = None
    assigned: CarrierView | None = None
    control: CarrierView | None = None
    anchor: tuple[int, int] | None = None
    pair_quality: float | None = None
    subset: str | None = None

    @property
    def has_pcse_pair(self) -> bool:
        return self.assigned is not None and self.control is not None

    def to(self, device: torch.device | str) -> FeatureRecord:
        return FeatureRecord(
            sample_id=self.sample_id,
            response=self.response,
            original=self.original.to(device),
            carrier_labels=self.carrier_labels.to(device),
            gold_labels=(
                self.gold_labels.to(device) if self.gold_labels is not None else None
            ),
            assigned=self.assigned.to(device) if self.assigned is not None else None,
            control=self.control.to(device) if self.control is not None else None,
            anchor=self.anchor,
            pair_quality=self.pair_quality,
            subset=self.subset,
        )


def _safe_artifact_path(root: Path, value: str) -> Path:
    normalized = value.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Artifact path must be a non-empty relative path")
    candidate = root.joinpath(*relative.parts)
    try:
        candidate.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("Artifact path escapes the manifest directory") from error
    return candidate


def _tensor(array: np.ndarray, *, dtype: torch.dtype) -> Tensor:
    value = torch.from_numpy(np.array(array, copy=True)).to(dtype=dtype)
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise ValueError("Carrier artifact contains non-finite values")
    return value


def _view(arrays: Any, prefix: str, word_count: int) -> CarrierView:
    names = (
        "word_features",
        "visual_features",
        "carrier_logits",
        "start_logits",
        "end_logits",
    )
    keys = {name: f"{prefix}{name}" for name in names}
    missing = [key for key in keys.values() if key not in arrays]
    if missing:
        raise ValueError(f"Carrier artifact misses arrays: {missing}")
    result = CarrierView(
        word_features=_tensor(arrays[keys["word_features"]], dtype=torch.float32),
        visual_features=_tensor(arrays[keys["visual_features"]], dtype=torch.float32),
        carrier_logits=_tensor(arrays[keys["carrier_logits"]], dtype=torch.float32),
        start_logits=_tensor(arrays[keys["start_logits"]], dtype=torch.float32),
        end_logits=_tensor(arrays[keys["end_logits"]], dtype=torch.float32),
    )
    if (
        result.word_features.ndim != 2
        or result.visual_features.shape != result.word_features.shape
    ):
        raise ValueError(
            "Carrier word/visual features must be matching rank-two arrays"
        )
    if result.word_count != word_count:
        raise ValueError("Carrier artifact word count differs from response")
    if result.carrier_logits.shape != (word_count, 5):
        raise ValueError("Carrier logits must have shape [words,5]")
    if result.start_logits.shape != (word_count,) or result.end_logits.shape != (
        word_count,
    ):
        raise ValueError("Carrier start/end logits must have shape [words]")
    return result


def load_feature_record(manifest_row: dict[str, Any], root: Path) -> FeatureRecord:
    required = {"sample_id", "response", "artifact"}
    missing = required.difference(manifest_row)
    if missing:
        raise ValueError(f"Manifest row misses {sorted(missing)}")
    sample_id = str(manifest_row["sample_id"])
    response = str(manifest_row["response"])
    if not sample_id or not response:
        raise ValueError("Sample id and response must be non-empty")
    word_count = len(re.findall(r"\S+", response))
    if word_count == 0:
        raise ValueError("Response contains no words")
    path = _safe_artifact_path(root, str(manifest_row["artifact"]))
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise FileNotFoundError("Carrier artifact must be an existing NPZ file")
    with np.load(path, allow_pickle=False) as arrays:
        original = _view(arrays, "", word_count)
        if "carrier_labels" not in arrays:
            raise ValueError("Carrier artifact misses carrier_labels")
        carrier_labels = _tensor(arrays["carrier_labels"], dtype=torch.long)
        if carrier_labels.shape != (word_count,):
            raise ValueError("carrier_labels must have shape [words]")
        gold_labels = (
            _tensor(arrays["gold_labels"], dtype=torch.long)
            if "gold_labels" in arrays
            else None
        )
        if gold_labels is not None and gold_labels.shape != (word_count,):
            raise ValueError("gold_labels must have shape [words]")
        has_assigned = "assigned_word_features" in arrays
        has_control = "control_word_features" in arrays
        if has_assigned != has_control:
            raise ValueError("PCSE artifacts require both assigned and control views")
        assigned = _view(arrays, "assigned_", word_count) if has_assigned else None
        control = _view(arrays, "control_", word_count) if has_control else None
        if assigned is not None and assigned.feature_size != original.feature_size:
            raise ValueError("Assigned feature width differs from original")
        if control is not None and control.feature_size != original.feature_size:
            raise ValueError("Control feature width differs from original")
        anchor = None
        pair_quality = None
        if has_assigned:
            if "anchor" not in arrays or "pair_quality" not in arrays:
                raise ValueError("PCSE artifact misses anchor or pair_quality")
            anchor_values = _tensor(arrays["anchor"], dtype=torch.long).tolist()
            if len(anchor_values) != 2:
                raise ValueError("PCSE anchor must contain two offsets")
            anchor = (int(anchor_values[0]), int(anchor_values[1]))
            if not 0 <= anchor[0] < anchor[1] <= word_count:
                raise ValueError("PCSE anchor is outside the response")
            pair_quality = float(np.asarray(arrays["pair_quality"]).reshape(()))
            if not 0.0 <= pair_quality <= 1.0:
                raise ValueError("PCSE pair_quality must be in [0,1]")
    return FeatureRecord(
        sample_id=sample_id,
        response=response,
        original=original,
        carrier_labels=carrier_labels,
        gold_labels=gold_labels,
        assigned=assigned,
        control=control,
        anchor=anchor,
        pair_quality=pair_quality,
        subset=(
            str(manifest_row["subset"])
            if manifest_row.get("subset") is not None
            else None
        ),
    )


class FeatureDataset(Sequence[FeatureRecord]):
    """Eagerly validated feature records from a JSONL manifest."""

    def __init__(self, manifest: Path) -> None:
        manifest = manifest.resolve()
        if not manifest.is_file():
            raise FileNotFoundError(f"Manifest does not exist: {manifest.name}")
        rows: list[FeatureRecord] = []
        seen: set[str] = set()
        for line_number, line in enumerate(
            manifest.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise TypeError(f"Manifest line {line_number} is not an object")
            record = load_feature_record(payload, manifest.parent)
            if record.sample_id in seen:
                raise ValueError(f"Duplicate sample id at manifest line {line_number}")
            seen.add(record.sample_id)
            rows.append(record)
        if not rows:
            raise ValueError("Feature manifest is empty")
        feature_sizes = {record.original.feature_size for record in rows}
        if len(feature_sizes) != 1:
            raise ValueError("Feature width changes across the manifest")
        self.manifest = manifest
        self.records = tuple(rows)

    @property
    def feature_size(self) -> int:
        return self.records[0].original.feature_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> FeatureRecord:
        return self.records[index]

    def __iter__(self) -> Iterator[FeatureRecord]:
        return iter(self.records)


__all__ = ["CarrierView", "FeatureDataset", "FeatureRecord", "load_feature_record"]
