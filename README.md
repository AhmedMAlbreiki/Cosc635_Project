# Learning Where to Heat

Code, trained models and result files for the course project *Learning Where to Heat*.

A heater network decides where to heat a 50 × 50 × 3 mm steel plate. It heats in six short passes, each based on what the
infrared camera has seen so far. A recurrent 3D U-Net reconstructs hidden defects from the 14 camera frames. Both networks
are trained end to end through a differentiable heat simulator, at a fixed 12 J per inspection. **Everything is
simulated**: the plate, the heat flow and the camera.

## Main results

| Comparison | Result (3D IoU, learned minus uniform heating) |
|---|---|
| Matched comparison at the standard camera noise (10 mK): 3 training seeds, 420 test plates | +0.09 points [−0.09, +0.26]: **equivalent** within the pre-registered ±0.5-point margin |
| Weak signal (50 mK camera noise), 3 seeds, exploratory | +1.05 points [+0.82, +1.28] at the best-validation checkpoints; **+0.32 [+0.19, +0.46] when both arms are compared at the same training step** (post hoc) |

On the course test panel (240 plates, 8 defect families), the released model reaches 84.2% 3D IoU. This number is
not a matched comparison with uniform heating; see the report for why matched comparisons were needed.

## Layout

```
code/
  engine/automation/   heat simulator, camera model, heater and reconstructor networks, training worker
  scripts/             training, evaluation and analysis
  configs/             training configurations (configs/suite/: the matched runs in the report)
  models/              3mm/ (released model), uniform_baseline/, uniform_init/,
                       suite/: A0 and N1 checkpoints (3 seeds x 2 arms) and the two same-step N1 checkpoints
  results/             per-plate results and summaries behind the reported numbers
  tests/               quick CPU tests of the statistics
suite/
  configs/             the same matched-run configurations with their pre-registration metadata
  *.py                 starting checkpoints for the matched runs, and the two report figures
```

## Setup

```
pip install torch==2.14.* --index-url https://download.pytorch.org/whl/cu130   # or the CPU build
pip install -r requirements.txt
```

All commands below run from `code/`. A GPU is optional for evaluation. On the CPU (`--device cpu`), the camera noise
uses a different random stream, so results differ slightly from the reported CUDA numbers.

Do not edit `code/engine/`: training checks the SHA-256 of every engine file. `.gitattributes` stops git from changing
line endings, which would also change those hashes.

## Quick check

Evaluate the released model on the first 8 held-out test plates (under a minute on a GPU):

```
python scripts/evaluate.py --checkpoint models/3mm/checkpoint.json --split test --limit 8 --out results/quick_check
```

## Reproduce the reported numbers from the shipped results (CPU, seconds)

```
python scripts/make_tables.py                    # course panel table -> results/test_tables.md
python scripts/analyze_suite.py confirm --learned A0_reference_L --uniform A0_reference_U --seeds 42 43 44 --out check
python scripts/analyze_suite.py confirm --learned N1_50mK_L --uniform N1_50mK_U --seeds 42 43 44 --panel test_v3 --out check
python scripts/matched_step_contrast.py          # N1 at the same training step (post hoc)
python scripts/analyze_suite.py gates --out check
python -m unittest discover -s tests
```

The first `confirm` prints +0.09 and EQUIVALENT. The second prints +1.05 and ADVANTAGE; the report labels this result
exploratory. `matched_step_contrast.py` prints +0.32 [+0.19, +0.46].

## Re-run an evaluation (GPU)

```
python scripts/evaluate.py    --checkpoint models/3mm/checkpoint.json --split test --out results/3mm_test_learned_rerun
python scripts/evaluate_v2.py --checkpoint models/suite/A0_reference_L_selected/checkpoint.json --out results/rerun/A0_reference_L
python scripts/evaluate_v3.py --checkpoint models/suite/N1_50mK_L_selected/checkpoint.json --out results/rerun/N1_50mK_L
```

`evaluate_v2.py` uses the 10 mK test panel (A0) and `evaluate_v3.py` the 50 mK panel (N1). The two same-step N1
checkpoints are `models/suite/N1_50mK_L_step1500` (seed 42) and `models/suite/N1_50mK_L_s44_step1700` (seed 44).

## Train

Each run takes several hours on one GPU (2,100 updates). The A0 runs start from the shipped checkpoints:

```
python scripts/train.py --config configs/suite/A0_reference_L.json --name suite_A0_reference_L --export models/suite/A0_reference_L_selected
python scripts/train.py --config configs/suite/A0_reference_U.json --name suite_A0_reference_U --export models/suite/A0_reference_U_selected
```

Runs that change the camera or the model (N1 and the other regimes) start from a converted copy of the released
model. Build it first: the learned arm (`_L`) converts `models/3mm`, the uniform arm (`_U`) converts `models/uniform_init`.

```
python ../suite/make_transfer_init.py --code-root . --source models/3mm/checkpoint.json --target-config configs/suite/N1_50mK_L.json --out models/suite/N1_50mK_L_init --verify
python scripts/train.py --config configs/suite/N1_50mK_L.json --name suite_N1_50mK_L --export models/suite/N1_50mK_L_selected
```

## Notes

- Tested with Python 3.14.6 and PyTorch 2.14.0 (CUDA 13.0) on an NVIDIA RTX 4080 (the matched runs). The released
  model and the course comparison used Python 3.11 and PyTorch 2.14.1 on an RTX 4090.
- Checkpoint manifests and result summaries record where files were on the original machines; home folders are
  shortened to `~`.
- Not included: intermediate checkpoints, training logs, and the checkpoints of the secondary regimes (B1, B2, C2, N2,
  N3, R4–R7, T6, X1–X4). Their configurations and result summaries are included.
