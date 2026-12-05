"""Atomic artifact writing and anonymous CSL checkpoint I/O."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from .config import CSLConfig, build_model
from .pipeline import CausalSpanLattice

CHECKPOINT_SCHEMA = "causal-span-lattice-checkpoint-v1"


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def save_checkpoint(model: CausalSpanLattice, config: CSLConfig, path: Path) -> None:
    """Save only method state and normalized metadata; never serialize paths."""

    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "method": "Causal-SpanLattice",
        "abbreviation": "CSL",
        "config": config.to_dict(),
        "state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }
    temporary = path.with_name(f".{path.name}.partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
    path: Path,
    *,
    device: torch.device,
) -> tuple[CausalSpanLattice, CSLConfig]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Checkpoint schema differs")
    if (
        payload.get("method") != "Causal-SpanLattice"
        or payload.get("abbreviation") != "CSL"
    ):
        raise ValueError("Checkpoint method identity differs")
    if not isinstance(payload.get("config"), dict) or not isinstance(
        payload.get("state_dict"), dict
    ):
        raise TypeError("Checkpoint payload is incomplete")
    config = CSLConfig.from_dict(payload["config"])
    model = build_model(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, config


__all__ = [
    "CHECKPOINT_SCHEMA",
    "load_checkpoint",
    "save_checkpoint",
    "write_json_atomic",
    "write_jsonl_atomic",
]
