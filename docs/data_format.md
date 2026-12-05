# Carrier artifact format

CSL consumes outputs of a frozen multimodal carrier. A manifest is UTF-8 JSONL
with one object per example:

```json
{
  "sample_id": "example-0001",
  "response": "The fixed response to localize.",
  "artifact": "records/example-0001.npz",
  "subset": "optional-evaluation-group"
}
```

`artifact` must be a relative path that remains inside the manifest directory.
Compressed arrays are loaded with `allow_pickle=False`.

## Required original-view arrays

| Key | Shape | Type | Meaning |
|---|---:|---|---|
| `word_features` | `[N,D]` | float | response-token carrier states |
| `visual_features` | `[N,D]` | float | localized visual support states |
| `carrier_logits` | `[N,5]` | float | O/B/I/E/S boundary logits |
| `start_logits` | `[N]` | float | boundary-start logits |
| `end_logits` | `[N]` | float | boundary-end logits |
| `carrier_labels` | `[N]` | int | gold-blind coarse carrier labels |

`N` is the number of whitespace words in `response`; `D` must match
`model.feature_size` in the configuration. Labels use `O=0, B=1, I=2, E=3,
S=4`.

Supervised training and scored evaluation additionally require:

| Key | Shape | Type | Meaning |
|---|---:|---|---|
| `gold_labels` | `[N]` | int | reference O/B/I/E/S labels |

Gold labels are used only by training losses and evaluation metrics. Candidate
generation and inference never receive them.

## PCSE training arrays

TOD training records include the same carrier outputs for two edited views.
Prefix every required original-view key with `assigned_` and `control_`, except
that `carrier_labels` remains the original candidate-generation source:

```text
assigned_word_features       control_word_features
assigned_visual_features     control_visual_features
assigned_carrier_logits      control_carrier_logits
assigned_start_logits        control_start_logits
assigned_end_logits          control_end_logits
```

They also contain:

| Key | Shape | Meaning |
|---|---:|---|---|
| `anchor` | `[2]` | zero-indexed half-open anchor interval |
| `pair_quality` | scalar | clipped PCSE pair quality in `[0.05,1]` |

All three views must have the same `N` and `D`. CSL generates the candidate
lattice exactly once from the original `carrier_labels` and passes the same
candidate tensor to all three scorer calls.

## Pair-preparation manifest

`csl-prepare-pairs` accepts UTF-8 JSONL rows with:

```json
{
  "sample_id": "example-0001",
  "image": "images/example-0001.png",
  "evidence_boxes": [[20, 30, 100, 140]],
  "anchor": [4, 7],
  "localizer_confidence": 0.9
}
```

Image paths must be relative to the manifest directory. Boxes are pixel-space
`[left, top, right, bottom]` coordinates. The command writes blurred-removal
assigned and matched-control views plus a sanitized manifest containing only
relative output paths and method-relevant metadata.
