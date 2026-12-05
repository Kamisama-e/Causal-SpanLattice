"""Raw-span and tagged-response evaluation."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass

OPEN_TAG = "<hallucination>"
CLOSE_TAG = "</hallucination>"
TAG_PATTERN = re.compile(r"</?hallucination>")
SPAN_PATTERN = re.compile(r"<hallucination>(.*?)</hallucination>", re.DOTALL)


@dataclass(frozen=True)
class SpanScore:
    precision: float
    recall: float
    f1: float
    true_positives: int
    predicted_spans: int
    gold_spans: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class TaggedResponseScore:
    f1m: float
    f1_iou: float
    partial_precision: float
    partial_recall: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def span_iou(left: tuple[int, int], right: tuple[int, int]) -> float:
    intersection = max(0, min(left[1], right[1]) - max(left[0], right[0]))
    union = (left[1] - left[0]) + (right[1] - right[0]) - intersection
    return intersection / union if union else 0.0


def _maximum_matches(
    predicted: list[tuple[int, int]],
    gold: list[tuple[int, int]],
    threshold: float,
) -> int:
    edges = [
        [
            index
            for index, target in enumerate(gold)
            if span_iou(source, target) >= threshold
        ]
        for source in predicted
    ]
    owners: dict[int, int] = {}

    def augment(source: int, seen: set[int]) -> bool:
        for target in edges[source]:
            if target in seen:
                continue
            seen.add(target)
            owner = owners.get(target)
            if owner is None or augment(owner, seen):
                owners[target] = source
                return True
        return False

    return sum(augment(source, set()) for source in range(len(predicted)))


def score_spans(
    predicted: Iterable[tuple[int, int]],
    gold: Iterable[tuple[int, int]],
    *,
    iou_threshold: float = 0.5,
) -> SpanScore:
    predicted_rows = list(predicted)
    gold_rows = list(gold)
    matches = _maximum_matches(predicted_rows, gold_rows, iou_threshold)
    precision = matches / len(predicted_rows) if predicted_rows else 0.0
    recall = matches / len(gold_rows) if gold_rows else 0.0
    denominator = precision + recall
    f1 = 2.0 * precision * recall / denominator if denominator else 0.0
    return SpanScore(
        precision, recall, f1, matches, len(predicted_rows), len(gold_rows)
    )


def render_tagged_response(response: str, spans: Iterable[tuple[int, int]]) -> str:
    """Wrap non-overlapping word spans while preserving the response verbatim."""

    offsets = [(match.start(), match.end()) for match in re.finditer(r"\S+", response)]
    rows = sorted((int(start), int(end)) for start, end in spans)
    if any(start < 0 or start >= end or end > len(offsets) for start, end in rows):
        raise ValueError("Prediction span is outside the response")
    if any(left[1] > right[0] for left, right in zip(rows, rows[1:], strict=False)):
        raise ValueError("Prediction spans overlap")
    chunks: list[str] = []
    cursor = 0
    for start, end in rows:
        char_start, char_end = offsets[start][0], offsets[end - 1][1]
        chunks.extend(
            (
                response[cursor:char_start],
                OPEN_TAG,
                response[char_start:char_end],
                CLOSE_TAG,
            )
        )
        cursor = char_end
    chunks.append(response[cursor:])
    return "".join(chunks)


def strip_tags(text: str) -> str:
    return TAG_PATTERN.sub("", text)


def extract_tagged_spans(text: str) -> list[tuple[int, int, str]]:
    plain = strip_tags(text)
    word_offsets = [
        (match.start(), match.end()) for match in re.finditer(r"\S+", plain)
    ]
    spans: list[tuple[int, int, str]] = []
    for match in SPAN_PATTERN.finditer(text):
        char_start = len(strip_tags(text[: match.start(1)]))
        char_end = len(strip_tags(text[: match.end(1)]))
        covered = [
            index
            for index, (start, end) in enumerate(word_offsets)
            if end > char_start and start < char_end
        ]
        if covered:
            start, end = covered[0], covered[-1] + 1
        else:
            start = sum(end <= char_start for _, end in word_offsets)
            end = start
        spans.append((start, end, match.group(1)))
    return spans


def _normalized_words(text: str) -> set[str]:
    return set(re.sub(r"[^\w\s°]", "", text).split())


def score_tagged_response(reference: str, prediction: str) -> TaggedResponseScore:
    predicted = extract_tagged_spans(prediction)
    gold = extract_tagged_spans(reference)
    predicted_ranges = [(start, end) for start, end, _ in predicted]
    gold_ranges = [(start, end) for start, end, _ in gold]
    f1_iou = score_spans(predicted_ranges, gold_ranges).f1
    partial_precision = (
        sum(
            max(
                (
                    len(_normalized_words(text) & _normalized_words(target))
                    / max(1, len(_normalized_words(text)))
                    for _, _, target in gold
                ),
                default=0.0,
            )
            for _, _, text in predicted
        )
        / len(predicted)
        if predicted
        else 0.0
    )
    partial_recall = (
        sum(
            max(
                (
                    len(_normalized_words(text) & _normalized_words(source))
                    / max(1, len(_normalized_words(text)))
                    for _, _, source in predicted
                ),
                default=0.0,
            )
            for _, _, text in gold
        )
        / len(gold)
        if gold
        else 0.0
    )
    denominator = partial_precision + partial_recall
    f1m = 2.0 * partial_precision * partial_recall / denominator if denominator else 0.0
    return TaggedResponseScore(f1m, f1_iou, partial_precision, partial_recall)


__all__ = [
    "SpanScore",
    "TaggedResponseScore",
    "extract_tagged_spans",
    "render_tagged_response",
    "score_spans",
    "score_tagged_response",
    "span_iou",
    "strip_tags",
]
