# Causal-SpanLattice (AAAI 2027)

Official PyTorch implementation of **Causal-SpanLattice (CSL)** for the AAAI 2027 paper *Counterfactual Evidence Distillation for Fine-Grained Multimodal Hallucination Localization*.

CSL preserves a fixed candidate identity across four stages:

1. **PCSE** measures assigned-removal score shifts relative to an appearance-matched control.
2. **TOD** distills both arm-conditional outcomes into an original-view student.
3. **ECLI** normalizes the predicted contrast with one global shared scale and injects a bounded residual into candidate energy.
4. **Global Interval Decoding** solves deterministic maximum-weight non-overlapping interval selection and copies response spans verbatim.

## Unified Hyperparameter Configuration

One single unified configuration (`configs/csl.yaml`) is applied identically across all benchmarks and evaluation subsets without per-dataset or per-subset parameter tuning:

- Random seed: `17`
- Maximum free-span length `L`: `32` words (`boundary_radius = 4`)
- Feature / projection / hidden widths: `384` / `64` (scorer) & `48` (student) / `192`
- Scorer / student dropout: `0.1` / `0.0`
- PCSE pair gates: confidence `>= 0.25`, `8` restarts x `128` control proposals, `IoU <= 0.05`, match cost `<= 3.0`
- Twin outcome bound `M`: `4.0` (`contrast_weight = 1.0`, `background_weight = 0.1`)
- TOD student optimization: `1` AdamW epoch, learning rate `3e-4`, weight decay `1e-2`, cosine annealing, gradient accumulation `8`, gradient clip `1.0`
- ECLI calibration optimization: `2` Adam epochs each for observational `(alpha, b)` and causal `beta` at learning rate `2e-2`
- Shared effect scale `sigma`: `75th` percentile of absolute original-view training effects (`floor = 1e-3`, `T = 1.0`)
- Decoder threshold `delta` and exact-anchor bonus `gamma`: `2.0` and `2.0`

## Installation

Python 3.10+ and PyTorch 2.1+ are required.

```bash
git clone https://github.com/Kamisama-e/Causal-SpanLattice.git
cd Causal-SpanLattice
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

## Quick CPU Smoke Test

Run the self-contained end-to-end verification on CPU:

```bash
csl-demo --config configs/csl.yaml
```

## End-to-End Pipeline

1. **Prepare counterfactual pairs** from localized anchor boxes:
   ```bash
   csl-prepare-pairs \
     --manifest data/localized_pairs.jsonl \
     --output-dir data/pcse_views \
     --seed 17
   ```
2. **Extract carrier arrays** following the NPZ schema in [`docs/data_format.md`](docs/data_format.md).
3. **Train CSL** with the unified configuration:
   ```bash
   csl-train \
     --manifest data/train.jsonl \
     --config configs/csl.yaml \
     --output checkpoints/csl.pt
   ```
4. **Evaluate on original-view inputs**:
   ```bash
   csl-evaluate \
     --manifest data/test.jsonl \
     --checkpoint checkpoints/csl.pt \
     --output-dir outputs/evaluation
   ```
