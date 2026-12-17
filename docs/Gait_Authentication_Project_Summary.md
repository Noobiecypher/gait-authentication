# Gait Authentication Project Summary

## Executive summary

This project studies continuous identity verification from smartphone
accelerometer gait signals. It asks whether a system can keep recognizing an
enrolled person as their walking changes between sessions, while preventing
false-accepted impostor signals from corrupting the person's stored templates.

The work began with multivariate Dynamic Time Warping (DTW) and a 10-person
Right Pocket benchmark. It expanded to a 92-participant, two-placement
collection, investigated guarded online template adaptation, and added
identity-disjoint convolutional embedding experiments. The data contains
meaningful identity signal, but session drift, uneven participant performance,
and false-accept/false-reject rates remain substantial. Results must always be
reported with their cohort and evaluation protocol because the repository
contains several distinct experiments.

## Problem and research idea

Gait is a potential unobtrusive biometric: a phone already carried by a person
can measure walking without requiring a fingerprint, face scan, or repeated
password entry. Continuous verification could detect when the phone is no
longer being carried by its enrolled owner.

Two problems make this difficult:

1. **Within-person drift:** pace, intensity, fatigue, footwear, surface, and
   sensor placement can change a person's signal between enrollment and use.
2. **Template poisoning:** online adaptation can accept an impostor sample and
   then make future impostor samples appear more like the enrolled person.

The core idea was to compare short gait sequences against enrollment templates,
then explore whether carefully guarded adaptation can accommodate genuine
changes without letting untrusted samples replace the original identity
reference.

## Dataset

The project uses the **200GaitData** smartphone accelerometer collection. Each
recording contains timestamps, three acceleration axes (`X`, `Y`, `Z`), and
walking labels:

- `G` means the outward “going” walk.
- `R` means the return walk.

Both labels describe accelerometer gait data; `R` is not a gyroscope stream.
The nominal sample rate is approximately 100 Hz, and acceleration is recorded
in units of gravity.

Two dataset scopes appear in the experiments:

| Scope | Recordings | Participants | Placement and evaluation use |
|---|---:|---:|---|
| Original benchmark | 20 | 10 | Right Pocket, Session 1 and Session 2 |
| Expanded collection | 272 | 92 | 144 Right Pocket and 128 Left Wrist recordings |

Within the expanded collection, 55 people have both Right Pocket sessions, 42
have both Left Wrist sessions, and 31 have all four placement/session
combinations. Participant coverage is incomplete, and participant ID 73 is
absent. The audit found no missing values and confirmed a consistent six-column
schema. It also found leading whitespace and doubled `.csv.csv` extensions in
raw filenames, plus two filename collisions. The manifest assigns canonical
recording identifiers to address those irregularities.

Raw data should remain immutable. The detailed audit and schema findings are in
[the dataset audit](../results/dataset_expansion/dataset_audit_report.md) and
[the schema comparison](../results/dataset_expansion/schema_comparison.md).

## Preprocessing and evaluation

The pipeline separates the `G` and `R` bouts, splits recordings at timestamp
discontinuities, and does not interpolate over pauses. It applies a fourth-order
zero-phase Butterworth low-pass filter (20 Hz) and segments continuous data into
overlapping windows.

The exact window and feature settings differ by experiment. Early benchmark
experiments commonly use two-second magnitude windows; later expanded-cohort
and CNN experiments commonly use four-second windows with 50% overlap. DTW
experiments also vary the feature representation, warping radius, and score
normalization. Do not treat results with different settings as a direct
comparison.

The common chronological protocol is:

1. **Enrollment:** Session 1; select a set of templates spread across the
   session.
2. **Validation:** the first chronological portion of Session 2; select the
   decision threshold and permitted parameters.
3. **Test:** the later Session 2 portion; evaluate using settings frozen on
   validation.

Some experiments instead use identity-disjoint folds, exhaustive impostor
comparisons, balanced 1:1 streams, multiple windows per decision, or fresh
Session 2 enrollment data. Those answer different questions and must be
identified explicitly.

## Approaches and rationale

### Fixed-template DTW

DTW aligns two time sequences while allowing limited nonlinear timing
differences. It is an interpretable baseline for gait, where the same person's
steps may occur at slightly different rates. Multiple Session 1 templates
represent variation in the enrolled walking signal; the minimum distance to a
gallery is compared with a threshold.

Acceleration magnitude reduces sensitivity to phone orientation. Standardized
tri-axial channels preserve directional information but can be more sensitive
to device rotation. A constrained warping band limits excessive sequence
distortion.

### Candidate-buffer dual-gallery adaptation

The adaptive design keeps a permanent gallery of Session 1 anchors separate
from a small, replaceable adaptive gallery. A candidate is promoted only after
passing a high-confidence check, contributing independent non-overlapping
evidence, forming a mutually consistent candidate cluster, and remaining
close to permanent anchors. A cluster medoid represents the promoted group.
Low-confidence attempts clear the candidate buffer.

This architecture is intended to make adaptation possible without allowing
dynamic templates to displace the original enrollment evidence. Simpler
single-attempt or shared-gallery updates were also tested to expose poisoning
risk.

### CNN gait embeddings

A 1D convolutional network maps each window into an embedding where same-person
signals should be close and different-person signals far apart. Experiments
used a cosine-margin identity objective (CosFace) and supervised contrastive
training. Cross-session CV holds out identities from model training and
development, then evaluates their Session 1 galleries against later Session 2
data. This tests generalization to unseen identities rather than merely
memorizing the evaluated people.

### Synthetic augmentation

Synthetic examples are virtual training variants of real windows, not new
recordings or participants:

- CNN minibatch augmentation time-resamples windows by roughly ±10%, scales
  signal amplitude between 0.7 and 1.4, and adds Gaussian noise.
- Optional virtual-session augmentation applies shared cadence changes,
  per-channel gains and biases, and (for three-axis input) small 3D rotations;
  it also adds local timing variation and sensor noise.

Virtual sessions are generated in memory from training identities. Validation
and test windows remain real and unchanged. The supervised-contrastive mode
uses real paired sessions and disallows virtual-session augmentation. Synthetic
augmentation can model selected variations, but it cannot substitute for
collecting new participants and sessions.

### Score fusion and calibration

The repository also evaluates averaging evidence across multiple windows,
score normalization, per-person thresholds, and alternative aggregation of
template distances. These methods can improve separation or account for
participant-specific score scales, at the cost of more walking time or a
calibration requirement. A study that adds labeled Session 2 enrollment
templates is a re-enrollment experiment, not a pure Session-1-only baseline.

## Results

Results below are representative values from the saved reports and tables.
They are deliberately separated by protocol.

| Experiment | Representative reported result | Interpretation |
|---|---|---|
| Original 10-person fixed DTW benchmark | FAR 43.78%, FRR 36.60%, balanced accuracy 59.81% | Useful initial baseline, but weak verification performance |
| Original candidate-buffer dual gallery | Approximately 59.65% balanced accuracy averaged over five stream seeds; zero poisoned promotions observed in those runs | Similar accuracy to fixed DTW, with fewer observed poisoned updates than simpler adaptation |
| Expanded 55-person fixed Right Pocket DTW | Test micro balanced accuracy 72.15%; macro 72.47%; macro FAR 29.14%, macro FRR 25.92% | Larger-cohort result; errors remain material |
| Expanded exhaustive validation comparison | Fixed and conservative dual gallery about 71.14% micro balanced accuracy; standard dual gallery about 71.12% | Adaptation did not yield a clear overall accuracy improvement in this protocol |
| Magnitude-based identity-disjoint CNN CV | Roughly 76% participant-macro balanced accuracy at longer evidence blocks versus roughly 74% for DTW in the default run | Promising signal, but paired confidence intervals include zero and results vary across seeds |
| Multi-window fusion | About 72.0% balanced accuracy for one window, increasing to about 75.6% for ten windows (approximately 40 seconds in that setup) | Longer evidence helps, but increases authentication latency |
| Per-person threshold and normalization studies | Some tables report approximately 76% balanced accuracy at longer evidence blocks | Calibration can help, but changes the required enrollment/use protocol |
| Additional Session 2 enrollment study | Up to roughly 91% balanced accuracy for long evidence blocks with spread Session 2 templates | Evidence that session drift matters; not comparable to Session-1-only enrollment |

The early 10-person and expanded 55-person metrics are not interchangeable. The
reports use different feature settings, thresholds, stream construction, and
impostor denominators. For example, exhaustive evaluation compares each window
with many non-owner galleries, whereas a balanced stream samples roughly one
impostor attempt per genuine attempt. FAR and balanced accuracy therefore need
their protocol and denominators stated.

The main conclusion is **not** that one method has conclusively solved gait
authentication. Results support three more cautious findings:

1. Gait contains useful identity information, especially with longer temporal
   evidence and suitable normalization.
2. Session drift is an important failure mode and differs significantly among
   people.
3. Guarded adaptation can suppress observed poisoning in specific experiments,
   but often updates rarely and has not established a general security
   guarantee.

### Matched same-session versus cross-session diagnostic

A matched diagnostic compared the same 55 people with the same eight Session 1
templates, four-second windows, and thresholding approach. Balanced accuracy
was 88.86%, 92.35%, and 93.55% for same-session tests at 4, 20, and 40 seconds.
Under cross-session evaluation, it was 72.20%, 73.86%, and 74.62%. At 40
seconds, the 18.93 percentage-point difference supports session change as a
major performance bottleneck in this setup. It does not identify the cause:
behavior, phone orientation, route, or other measurement conditions may all
contribute. The full table is in
[session_drift_comparison.csv](../results/score_analysis/session_drift_comparison.csv).

### CNN seed variation

The identity-disjoint magnitude CV results vary materially between training
seeds. The seed-42 comparison showed prototype CNN gains over DTW whose paired
participant-bootstrap intervals included zero at 4, 20, and 40 seconds. In the
seed-2026 run, the paired gains were +6.94 percentage points at 4 seconds
(95% interval +2.75 to +11.25), +6.21 points at 20 seconds (+1.51 to +11.04),
and +4.26 points at 40 seconds (-0.43 to +8.98). Some runs therefore support
improvement at shorter evidence durations, while the result at 40 seconds is
uncertain. These intervals capture participant sampling within a run, not
retraining variability. Report the seed and avoid presenting the best run as
the expected result.

## Bottlenecks and recommendations

1. **False accepts and false rejects remain high.** Report FAR and FRR at
   relevant operating thresholds, not only balanced accuracy. Decide acceptable
   false-accept risk before considering deployment.
2. **One global threshold does not fit every person.** Test user-specific
   calibration or guided re-enrollment, with a clear statement of the labeled
   data and time required.
3. **Security gates suppress genuine updates too.** Track each stage of the
   candidate funnel; tune conservatism on validation only; test sustained and
   repeated impostor attempts; and keep permanent enrollment anchors immutable.
4. **Longer windows add latency.** Measure accuracy against seconds of walking
   and evaluate early-stop or streaming decisions.
5. **The collection is small and incomplete for some comparisons.** Add real
   participants, repeat-session data, and cross-placement tests. Repeat model
   training across seeds and identity splits.
6. **Augmentation needs real-world validation.** Compare matched real-only and
   augmented training runs across multiple seeds; keep generated samples out of
   validation and test.
7. **Historical results use different protocols.** Maintain a run manifest
   recording cohort, features, windowing, threshold selection, impostor
   sampling, seed, and data partition. Treat oracle/re-enrollment results as
   upper bounds or separate use cases.

## Project organization and reproducibility

Source and tests remain at the repository root or under `src/` and `tests/`.
Generated arrays belong in `results/scores/`, cross-session CNN CSVs in
`results/embedding_cv/`, and post-processing analysis CSVs in
`results/score_analysis/`. Human-readable experiment reports and their existing
supporting figures remain grouped under `results/`. Preserve `.npz` score
matrices because they allow analysis scripts to run without recomputing
expensive distances.

Use the immutable raw data, manifest, scripts, reports, and saved results as
the evidence base. The current experiment reports are not fully consistent
with one another; reconcile each headline claim to its exact CSV/JSON and
generating script before presenting it as a final result.

## Key references

- [Project README](../README.md)
- [Expanded dataset audit](../results/dataset_expansion/dataset_audit_report.md)
- [Expanded Right Pocket baseline](../results/expanded_rp_baseline/baseline_report.md)
- [Fair adaptive comparison](../results/fair_adaptive_comparison/fair_comparison_report.md)
- [Adaptive diagnostics](../results/progress_meeting/adaptation_diagnostics_report.md)
- [Parameter optimization](../results/parameter_optimization_report.md)
- [Cross-session embedding CV source](../cross_session_embedding_cv.py)
