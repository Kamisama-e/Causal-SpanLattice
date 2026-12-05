"""Paired Counterfactual Span Effect (PCSE) utilities."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch import Tensor

from .span_scorer import SpanScores

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class TwinEffects:
    """Potential score changes for assigned and matched-control views."""

    assigned: Tensor
    control: Tensor

    @property
    def contrast(self) -> Tensor:
        return paired_span_effect(self.assigned, self.control)


@dataclass(frozen=True)
class PCSEPair:
    assigned_image: Image.Image
    control_image: Image.Image
    assigned_box: Box
    control_box: Box
    match_cost: float
    quality: float


def paired_span_effect(assigned: Tensor, control: Tensor) -> Tensor:
    """Return the orientation-preserving assigned-minus-control contrast."""

    if assigned.shape != control.shape:
        raise ValueError("PCSE arms must have identical shapes")
    if not torch.isfinite(assigned).all() or not torch.isfinite(control).all():
        raise ValueError("PCSE arms must be finite")
    return assigned - control


def aligned_pcse_teacher(
    original: SpanScores,
    assigned: SpanScores,
    control: SpanScores,
    *,
    original_candidates: Tensor,
    assigned_candidates: Tensor,
    control_candidates: Tensor,
) -> TwinEffects:
    """Measure potential changes on one immutable candidate tensor."""

    if not torch.equal(original_candidates, assigned_candidates) or not torch.equal(
        original_candidates, control_candidates
    ):
        raise ValueError("PCSE candidate identities changed across image views")
    shape = original.energies.shape
    if assigned.energies.shape != shape or control.energies.shape != shape:
        raise ValueError("PCSE score lattices are not aligned")
    if not all(
        torch.isfinite(value).all()
        for value in (original.energies, assigned.energies, control.energies)
    ):
        raise ValueError("PCSE energies must be finite")
    return TwinEffects(
        assigned=assigned.energies - original.energies,
        control=control.energies - original.energies,
    )


def clamp_box(box: Iterable[float], width: int, height: int) -> Box:
    values = tuple(float(value) for value in box)
    if len(values) != 4 or width <= 0 or height <= 0:
        raise ValueError("Box or image dimensions are invalid")
    left, top, right, bottom = values
    clamped = (
        max(0, min(width - 1, round(left))),
        max(0, min(height - 1, round(top))),
        max(1, min(width, round(right))),
        max(1, min(height, round(bottom))),
    )
    if clamped[0] >= clamped[2] or clamped[1] >= clamped[3]:
        raise ValueError("Evidence box is empty after clamping")
    return clamped


def box_iou(left: Box, right: Box) -> float:
    intersection_width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    intersection_height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = intersection_width * intersection_height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def _rng(sample_id: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:pcse:{sample_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _descriptor(image_array: np.ndarray, box: Box) -> np.ndarray:
    left, top, right, bottom = box
    patch = image_array[top:bottom, left:right].astype(np.float32)
    if not patch.size:
        return np.zeros(7, dtype=np.float32)
    means = patch.mean(axis=(0, 1))
    standard_deviations = patch.std(axis=(0, 1))
    gray = patch.mean(axis=2)
    edge_x = np.abs(np.diff(gray, axis=1)).mean() if patch.shape[1] > 1 else 0.0
    edge_y = np.abs(np.diff(gray, axis=0)).mean() if patch.shape[0] > 1 else 0.0
    return np.concatenate((means, standard_deviations, [edge_x + edge_y]))


def sample_matched_control(
    image: Image.Image,
    assigned_box: Box,
    sample_id: str,
    *,
    seed: int = 17,
    restarts: int = 8,
    candidates: int = 128,
    maximum_iou: float = 0.05,
    maximum_cost: float = 3.0,
) -> tuple[Box, float]:
    """Choose the lowest-cost equal-geometry admissible control box."""

    if restarts <= 0 or candidates <= 0 or not 0.0 <= maximum_iou <= 1.0:
        raise ValueError("Control sampling configuration is invalid")
    image = image.convert("RGB")
    width, height = image.size
    box_width = assigned_box[2] - assigned_box[0]
    box_height = assigned_box[3] - assigned_box[1]
    if box_width <= 0 or box_height <= 0 or box_width > width or box_height > height:
        raise ValueError("Assigned box does not fit the image")
    image_array = np.asarray(image)
    assigned_descriptor = _descriptor(image_array, assigned_box)
    normalization = np.asarray([64, 64, 64, 64, 64, 64, 32], dtype=np.float32)
    assigned_center = np.asarray(
        [
            (assigned_box[0] + assigned_box[2]) / (2 * width),
            (assigned_box[1] + assigned_box[3]) / (2 * height),
        ]
    )
    best: tuple[float, Box] | None = None
    for restart in range(restarts):
        generator = _rng(f"{sample_id}:{restart}", seed)
        for _ in range(candidates):
            left = int(generator.integers(0, max(1, width - box_width + 1)))
            top = int(generator.integers(0, max(1, height - box_height + 1)))
            candidate = (left, top, left + box_width, top + box_height)
            if box_iou(candidate, assigned_box) > maximum_iou:
                continue
            descriptor_cost = float(
                np.linalg.norm(
                    (_descriptor(image_array, candidate) - assigned_descriptor)
                    / normalization
                )
            )
            center = np.asarray(
                [
                    (candidate[0] + candidate[2]) / (2 * width),
                    (candidate[1] + candidate[3]) / (2 * height),
                ]
            )
            cost = descriptor_cost + 0.1 * float(np.linalg.norm(center - assigned_center))
            if best is None or cost < best[0]:
                best = (cost, candidate)
        if best is not None and best[0] <= maximum_cost:
            break
    if best is None or best[0] > maximum_cost:
        raise RuntimeError("No admissible appearance-matched control was found")
    return best[1], best[0]


def remove_region(image: Image.Image, box: Box) -> Image.Image:
    """Apply the same feathered blur-neutral renderer to one box."""

    image = image.convert("RGB")
    blurred = image.filter(ImageFilter.GaussianBlur(radius=8.0))
    neutral = Image.new("RGB", image.size, (127, 127, 127))
    removed = Image.blend(blurred, neutral, alpha=0.8)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rectangle(
        (box[0], box[1], box[2] - 1, box[3] - 1),
        fill=255,
    )
    mask = mask.filter(ImageFilter.GaussianBlur(radius=3.0))
    return Image.composite(removed, image, mask)


def build_pcse_pair(
    image: Image.Image,
    evidence_box: Iterable[float],
    sample_id: str,
    *,
    localizer_confidence: float = 1.0,
    minimum_confidence: float = 0.25,
    seed: int = 17,
) -> PCSEPair:
    """Build assigned/control removals and the paper-defined pair quality."""

    if not 0.0 <= localizer_confidence <= 1.0:
        raise ValueError("Localizer confidence must be in [0,1]")
    if localizer_confidence < minimum_confidence:
        raise ValueError("Localizer confidence falls below the retention gate")
    assigned_box = clamp_box(evidence_box, *image.size)
    control_box, cost = sample_matched_control(
        image,
        assigned_box,
        sample_id,
        seed=seed,
    )
    quality = float(np.clip(localizer_confidence * math.exp(-cost), 0.05, 1.0))
    return PCSEPair(
        assigned_image=remove_region(image, assigned_box),
        control_image=remove_region(image, control_box),
        assigned_box=assigned_box,
        control_box=control_box,
        match_cost=cost,
        quality=quality,
    )


__all__ = [
    "Box",
    "PCSEPair",
    "TwinEffects",
    "aligned_pcse_teacher",
    "box_iou",
    "build_pcse_pair",
    "paired_span_effect",
    "remove_region",
    "sample_matched_control",
]
