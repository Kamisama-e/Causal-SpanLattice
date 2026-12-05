from __future__ import annotations

import torch

from causal_span_lattice.candidates import (
    CandidateSource,
    generate_span_candidates,
)
from causal_span_lattice.decoder import decode_span_lattice


def test_free_lattice_preserves_long_exact_carrier() -> None:
    labels = [1, 2, 2, 3]
    candidates = generate_span_candidates(
        labels,
        max_span_length=2,
        boundary_radius=0,
    )
    rows = {tuple(row) for row in candidates.tolist()}
    assert (1, 2, int(CandidateSource.FREE), 0) in rows
    assert (0, 4, int(CandidateSource.EXACT), 1) in rows
    assert len({row[:2] for row in rows}) == len(rows)


def test_global_decoder_is_nonoverlapping_and_deterministic() -> None:
    candidates = torch.tensor(
        [
            [0, 2, 2, 1],
            [1, 3, 0, 0],
            [3, 4, 0, 0],
            [0, 1, 0, 0],
        ]
    )
    energies = torch.tensor([-0.1, 1.0, 0.8, -0.1])
    spans = decode_span_lattice(
        candidates,
        energies,
        threshold=0.0,
        exact_candidate_bonus=0.0,
    )
    assert spans == [(1, 3), (3, 4)]
    assert spans == decode_span_lattice(
        candidates,
        energies,
        threshold=0.0,
        exact_candidate_bonus=0.0,
    )


def test_exact_candidate_bonus_can_restore_anchor() -> None:
    candidates = torch.tensor([[0, 2, 2, 1], [0, 1, 0, 0]])
    energies = torch.tensor([-0.1, 0.2])
    assert decode_span_lattice(
        candidates,
        energies,
        threshold=0.0,
        exact_candidate_bonus=1.0,
    ) == [(0, 2)]
