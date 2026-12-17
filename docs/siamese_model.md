# Siamese gait verification

`train_siamese.py` trains a shared-weight 1D convolutional encoder using
balanced genuine/impostor pairs and contrastive loss. Embeddings are L2
normalized. Training identities and development identities are disjoint from
each other and from the 55-person Right Pocket evaluation cohort.

The evaluation protocol uses eight evenly spaced Session-1 enrollment windows
per cohort identity. Session 2 is split chronologically: its first half sets
the decision threshold, and the untouched second half reports FAR, FRR, and
balanced accuracy. Windows are thinned before non-overlapping blocks are
formed. The report compares distances to the mean enrollment prototype with
the minimum distance to any of the eight enrollment templates.

## Run

Install the base project requirements and a PyTorch build suitable for your
machine:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch
```

Run a synthetic smoke test, then train and evaluate using the local processed
dataset:

```powershell
python train_siamese.py --demo --epochs 2 --steps-per-epoch 10
python train_siamese.py
```

Use `--feature-mode znorm_xyz` for three-axis input, `--cpu` to force CPU
execution, and `--epochs`, `--steps-per-epoch`, or `--batch-pairs` to adjust
training. The model is selected only on external development identities. The
held-out cohort's Session-2 test partition is used only for final reporting.

Aggregate metrics are written to `results/siamese/siamese_results.csv`. Model
weights and per-window embeddings or biometric scores are not exported by the
script. The raw and processed gait recordings remain local and should not be
committed or uploaded.

## Recorded experiment

The real-data run used seed 42, CPU execution, 10 epochs, 30 steps per epoch,
32 pairs per batch, a 32-dimensional embedding, and width 16. The candidate
checkpoint was epoch 7 (external development EER 20.94%). The training pool
contained 8,053 windows from 34 external identities, split into 27 training
and 7 development identities. Final results cover the held-out 55-person
cohort. Session-2 test thresholds were calibrated only on the chronological
validation half.

| Scorer | Block windows | Validation EER | Test FAR | Test FRR | Test balanced accuracy | Test diagnostic EER |
|---|---:|---:|---:|---:|---:|---:|
| Siamese prototype | 1 | 33.85% | 33.00% | 33.36% | 66.82% | 33.21% |
| Siamese prototype | 5 | 33.01% | 32.33% | 34.59% | 66.54% | 33.44% |
| Siamese prototype | 10 | 32.88% | 32.46% | 34.48% | 66.53% | 33.11% |
| Siamese min-of-8 | 1 | 34.51% | 34.16% | 35.39% | 65.23% | 34.61% |
| Siamese min-of-8 | 5 | 34.31% | 34.16% | 35.25% | 65.30% | 34.59% |
| Siamese min-of-8 | 10 | 34.59% | 34.74% | 32.41% | 66.42% | 34.14% |

For comparison, the existing DTW score matrix evaluated on the same held-out
windows produced test balanced accuracy of 72.00%, 74.01%, and 75.61% for 1, 5,
and 10 block windows, respectively. The Siamese prototype therefore trailed
DTW by 5.18, 7.47, and 9.08 percentage points. The minimum-of-eight Siamese
scorer also underperformed its prototype scorer. These are single-seed
experimental results: this implementation is a working research baseline, not
evidence that Siamese scoring improves this dataset. The aggregate output is
saved to `results/siamese/siamese_results.csv`.
