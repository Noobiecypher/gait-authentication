"""Train and evaluate a shared-weight Siamese CNN for gait verification.

The encoder is trained with balanced genuine/impostor pairs and contrastive
loss. Training and checkpoint selection use identities outside the 55-person
Right Pocket cross-session evaluation cohort.
"""
import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseEncoder(nn.Module):
    """Shared 1D convolutional encoder; call the same instance for both inputs."""

    def __init__(self, in_channels=1, embedding_size=64, width=24, dropout=0.2):
        super().__init__()
        channels = [in_channels, width, width * 2, width * 4, width * 4]
        layers = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            layers.extend(
                [
                    nn.Conv1d(in_ch, out_ch, kernel_size=7, padding=3, bias=False),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv1d(out_ch, out_ch, kernel_size=7, padding=3, bias=False),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(2),
                ]
            )
        self.encoder = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(channels[-1] * 2, embedding_size)

    def forward(self, signals):
        features = self.encoder(signals)
        pooled = torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=1)
        return F.normalize(self.projection(self.dropout(pooled)), p=2, dim=1)


def contrastive_loss(embedding_a, embedding_b, same_person, margin=1.0):
    """Pull genuine pairs together and push impostor pairs beyond ``margin``."""
    distance = F.pairwise_distance(embedding_a, embedding_b)
    same_person = same_person.to(dtype=distance.dtype)
    positive = same_person * distance.square()
    negative = (1.0 - same_person) * F.relu(margin - distance).square()
    return 0.5 * (positive + negative).mean()


def augment_batch(signals):
    """Apply mild time stretch, gain variation, and sensor noise."""
    batch, channels, length = signals.shape
    center = (length - 1) / 2
    scale = torch.empty(batch, 1, 1, device=signals.device).uniform_(0.9, 1.1)
    positions = center + (
        torch.arange(length, device=signals.device, dtype=signals.dtype)[None, None, :]
        - center
    ) * scale
    positions = positions.clamp(0, length - 1)
    lower = positions.floor().long().expand(batch, channels, length)
    upper = positions.ceil().long().expand(batch, channels, length)
    fraction = positions - positions.floor()
    stretched = torch.gather(signals, 2, lower) * (1.0 - fraction)
    stretched += torch.gather(signals, 2, upper) * fraction
    gain = torch.empty(batch, 1, 1, device=signals.device).uniform_(0.75, 1.3)
    return stretched * gain + 0.03 * torch.randn_like(stretched)


def sample_pairs(pool, pair_count, rng):
    """Return balanced genuine/impostor pairs without adjacent genuine windows."""
    identities = [pid for pid, windows in pool.items() if len(windows) >= 3]
    if len(identities) < 2:
        raise ValueError("Pair training requires two identities with at least three windows each.")

    positive_count = pair_count // 2
    negative_count = pair_count - positive_count
    left = np.empty((pair_count,) + next(iter(pool.values())).shape[1:], dtype=np.float32)
    right = np.empty_like(left)
    same = np.zeros(pair_count, dtype=np.float32)

    positive_ids = rng.choice(identities, size=positive_count)
    for pid in np.unique(positive_ids):
        rows = np.flatnonzero(positive_ids == pid)
        windows = pool[int(pid)]
        first = rng.integers(0, len(windows), size=len(rows))
        second = rng.integers(0, len(windows), size=len(rows))
        too_close = np.abs(first - second) <= 1
        while np.any(too_close):
            second[too_close] = rng.integers(0, len(windows), size=int(too_close.sum()))
            too_close = np.abs(first - second) <= 1
        left[rows] = windows[first]
        right[rows] = windows[second]
        same[rows] = 1.0

    negative_ids = rng.integers(0, len(identities), size=negative_count)
    other_ids = rng.integers(0, len(identities) - 1, size=negative_count)
    other_ids += other_ids >= negative_ids
    start = positive_count
    for offset, (first_id, second_id) in enumerate(zip(negative_ids, other_ids)):
        first_windows = pool[identities[int(first_id)]]
        second_windows = pool[identities[int(second_id)]]
        left[start + offset] = first_windows[rng.integers(len(first_windows))]
        right[start + offset] = second_windows[rng.integers(len(second_windows))]
    return left, right, same


def load_real(feature_mode):
    """Load the established RP cohort and disjoint external-ID training pool."""
    from src.data_loader import load_manifest
    from src.experiments import partition_enrol_val_test, transform_window_features
    from src.preprocessing import get_expanded_processed_data_dir
    from src.segmentation import extract_windows_from_segment

    manifest = load_manifest()
    rp = manifest[manifest["placement"] == "RP"]
    session1 = set(rp.loc[rp["session_int"] == 1, "participant_id"])
    session2 = set(rp.loc[rp["session_int"] == 2, "participant_id"])
    cohort = sorted(session1 & session2)
    if len(cohort) != 55:
        raise RuntimeError(f"Expected 55 cross-session RP identities, found {len(cohort)}.")
    training_ids = sorted(set(rp["participant_id"]) - set(cohort))

    processed_dir = get_expanded_processed_data_dir()
    if not os.path.isdir(processed_dir):
        raise FileNotFoundError(f"Processed data directory not found: {processed_dir}")
    files = os.listdir(processed_dir)

    def load_person(pid, sessions=(1, 2)):
        windows = []
        for session in sessions:
            prefix = f"sub{pid}-rp-s{session}_"
            for name in sorted(file for file in files if file.startswith(prefix)):
                frame = pd.read_csv(os.path.join(processed_dir, name))
                windows.extend(
                    extract_windows_from_segment(frame, window_size=400, step_size=200)
                )
        return windows

    cohort_windows = []
    for pid in cohort:
        cohort_windows.extend(load_person(pid))
    cohort_windows = transform_window_features(cohort_windows, feature_mode)
    enrollment, validation, test = partition_enrol_val_test(cohort_windows, val_ratio=0.5)

    def arrays_by_person(by_person):
        arrays, owners, times = [], [], []
        for pid in cohort:
            person_windows = by_person.get(pid, [])
            arrays.extend(np.asarray(window.data, dtype=np.float32) for window in person_windows)
            owners.extend([pid] * len(person_windows))
            times.extend(range(len(person_windows)))
        return np.stack(arrays), np.asarray(owners), np.asarray(times, dtype=float)

    templates = {}
    for pid in cohort:
        person_windows = enrollment.get(pid, [])
        if not person_windows:
            raise RuntimeError(f"Participant {pid} has no Session-1 enrollment windows.")
        selected = (
            person_windows
            if len(person_windows) < 8
            else [person_windows[i] for i in np.linspace(0, len(person_windows) - 1, 8, dtype=int)]
        )
        templates[pid] = np.stack(
            [np.asarray(window.data, dtype=np.float32) for window in selected]
        )
    if any(not validation.get(pid) or not test.get(pid) for pid in cohort):
        raise RuntimeError("Every cohort identity must have validation and test windows.")

    training = {}
    for pid in training_ids:
        windows = load_person(pid)
        if windows:
            transformed = transform_window_features(windows, feature_mode)
            training[pid] = np.stack(
                [np.asarray(window.data, dtype=np.float32) for window in transformed]
            )
    if sum(len(windows) >= 3 for windows in training.values()) < 4:
        raise RuntimeError("At least four external training identities need three or more windows.")

    print(
        f"[data] held-out cohort={len(cohort)} | external training identities={len(training)} "
        f"| training windows={sum(len(windows) for windows in training.values())}"
    )
    return {
        "train": training,
        "cohort": cohort,
        "templates": templates,
        "val": arrays_by_person(validation),
        "test": arrays_by_person(test),
    }


def load_demo(seed=42, length=400, training_people=20, cohort_people=10):
    """Generate deterministic synthetic sequences for a quick pipeline smoke test."""
    rng = np.random.default_rng(seed)
    time_axis = np.arange(length, dtype=np.float32) / 100

    def identity_windows(person, count, drift=0.0):
        frequency, phase = person
        signals = []
        for _ in range(count):
            shifted = frequency * (1 + rng.normal(0, 0.025 + 0.02 * drift))
            signal = np.sin(2 * np.pi * shifted * time_axis + phase)
            signal += 0.35 * np.sin(4 * np.pi * shifted * time_axis + phase / 2)
            signal *= rng.normal(1.0, 0.1 + 0.1 * drift)
            signal += rng.normal(0, 0.12, length)
            signal = (signal - signal.mean()) / (signal.std() + 1e-8)
            signals.append(signal[:, None].astype(np.float32))
        return np.stack(signals)

    training = {}
    for index in range(training_people):
        person = (rng.uniform(1.5, 2.5), rng.uniform(0, 2 * np.pi))
        training[1000 + index] = identity_windows(person, 48)
    cohort = list(range(cohort_people))
    templates, val, test = {}, [], []
    val_owners, test_owners, val_times, test_times = [], [], [], []
    for pid in cohort:
        person = (rng.uniform(1.5, 2.5), rng.uniform(0, 2 * np.pi))
        templates[pid] = identity_windows(person, 8)
        val_part = identity_windows(person, 32, drift=1)
        test_part = identity_windows(person, 32, drift=1)
        val.extend(val_part)
        test.extend(test_part)
        val_owners.extend([pid] * len(val_part))
        test_owners.extend([pid] * len(test_part))
        val_times.extend(range(len(val_part)))
        test_times.extend(range(len(test_part)))
    return {
        "train": training,
        "cohort": cohort,
        "templates": templates,
        "val": (np.stack(val), np.asarray(val_owners), np.asarray(val_times, dtype=float)),
        "test": (np.stack(test), np.asarray(test_owners), np.asarray(test_times, dtype=float)),
    }


@torch.no_grad()
def embed(model, arrays, device, batch_size=256):
    model.eval()
    outputs = []
    for start in range(0, len(arrays), batch_size):
        signals = torch.from_numpy(arrays[start : start + batch_size]).permute(0, 2, 1)
        outputs.append(model(signals.to(device)).cpu().numpy())
    return np.concatenate(outputs)


def development_eer(model, pool, identities, device, rng, limit_per_identity=64):
    """Select epochs on non-cohort identities, excluding adjacent overlapping windows."""
    arrays, owners, order = [], [], []
    for pid in identities:
        windows = pool[pid]
        count = min(limit_per_identity, len(windows))
        indices = np.linspace(0, len(windows) - 1, count, dtype=int)
        arrays.extend(windows[indices])
        owners.extend([pid] * count)
        order.extend(indices)
    embeddings = embed(model, np.stack(arrays), device)
    distances = 1.0 - embeddings @ embeddings.T
    identities_array = np.asarray(owners)
    order_array = np.asarray(order)
    upper = np.triu_indices(len(embeddings), k=1)
    same = identities_array[upper[0]] == identities_array[upper[1]]
    independent = np.abs(order_array[upper[0]] - order_array[upper[1]]) > 1
    genuine = distances[upper][same & independent]
    impostor = distances[upper][~same]
    if not len(genuine) or not len(impostor):
        raise RuntimeError("The disjoint development set needs genuine and impostor pairs.")
    if len(impostor) > 300_000:
        impostor = rng.choice(impostor, 300_000, replace=False)
    _, far, frr = eer_threshold(genuine, impostor)
    return 100 * (far + frr) / 2


def eer_threshold(genuine, impostor):
    thresholds = np.unique(np.concatenate((genuine, impostor)))
    frr = 1.0 - np.searchsorted(np.sort(genuine), thresholds, side="right") / len(genuine)
    far = np.searchsorted(np.sort(impostor), thresholds, side="right") / len(impostor)
    index = np.argmin(np.abs(far - frr))
    return float(thresholds[index]), float(far[index]), float(frr[index])


def _block_scores(distances, owners, times, gallery_ids, block_size, stride=2):
    gallery_index = {pid: index for index, pid in enumerate(gallery_ids)}
    genuine, impostor = [], []
    for pid in np.unique(owners):
        if pid not in gallery_index:
            continue
        indices = np.flatnonzero(owners == pid)
        indices = indices[np.argsort(times[indices])][::stride]
        count = len(indices) // block_size
        if not count:
            continue
        blocks = distances[indices[: count * block_size]].reshape(
            count, block_size, -1
        ).mean(axis=1)
        own_column = gallery_index[pid]
        genuine.append(blocks[:, own_column])
        impostor.append(np.delete(blocks, own_column, axis=1).ravel())
    if not genuine or not impostor:
        raise RuntimeError("Not enough windows to evaluate the requested block size.")
    return np.concatenate(genuine), np.concatenate(impostor)


def evaluate_scores(data, scores, scorer, block_sizes):
    val_scores, val_owners, val_times = data["val"]
    test_scores, test_owners, test_times = data["test"]
    rows = []
    for block_size in block_sizes:
        val_gen, val_imp = _block_scores(
            scores["val"], val_owners, val_times, data["cohort"], block_size
        )
        test_gen, test_imp = _block_scores(
            scores["test"], test_owners, test_times, data["cohort"], block_size
        )
        threshold, val_far, val_frr = eer_threshold(val_gen, val_imp)
        test_far = float(np.mean(test_imp <= threshold))
        test_frr = float(np.mean(test_gen > threshold))
        _, diagnostic_far, diagnostic_frr = eer_threshold(test_gen, test_imp)
        rows.append(
            {
                "scorer": scorer,
                "block_windows": block_size,
                "validation_eer_pct": 100 * (val_far + val_frr) / 2,
                "test_far_pct": 100 * test_far,
                "test_frr_pct": 100 * test_frr,
                "test_balanced_accuracy_pct": 100 * (1 - (test_far + test_frr) / 2),
                "test_diagnostic_eer_pct": 100 * (diagnostic_far + diagnostic_frr) / 2,
                "test_genuine_blocks": len(test_gen),
                "test_impostor_scores": len(test_imp),
            }
        )
    return rows


def train(args):
    if args.epochs < 1 or args.batch_pairs < 2 or args.steps_per_epoch < 1:
        raise ValueError("--epochs and --steps-per-epoch must be positive; --batch-pairs must be >= 2.")
    if args.embedding_size < 2 or args.width < 2 or args.margin <= 0:
        raise ValueError("--embedding-size, --width, and --margin must be positive.")
    if args.threads < 1 or any(size < 1 for size in args.block_sizes):
        raise ValueError("--threads and every --block-sizes value must be positive.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data = load_demo(args.seed) if args.demo else load_real(args.feature_mode)
    print(f"[device] {device}")

    identities = sorted(data["train"])
    rng.shuffle(identities)
    if len(identities) < 4:
        raise RuntimeError("At least four external identities are required for train/dev.")
    dev_count = min(len(identities) - 2, max(2, round(args.dev_fraction * len(identities))))
    dev_ids, train_ids = identities[:dev_count], identities[dev_count:]
    training_pool = {pid: data["train"][pid] for pid in train_ids}
    print(
        f"[split] train={len(train_ids)} identities | dev={len(dev_ids)} identities "
        f"| held-out cohort={len(data['cohort'])}"
    )

    model = SiameseEncoder(
        in_channels=next(iter(training_pool.values())).shape[2],
        embedding_size=args.embedding_size,
        width=args.width,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_eer, best_state = np.inf, None
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            first, second, same = sample_pairs(
                training_pool, args.batch_pairs, rng
            )
            first_tensor = torch.from_numpy(first).permute(0, 2, 1).to(device)
            second_tensor = torch.from_numpy(second).permute(0, 2, 1).to(device)
            if not args.no_aug:
                first_tensor = augment_batch(first_tensor)
                second_tensor = augment_batch(second_tensor)
            first_embedding = model(first_tensor)
            second_embedding = model(second_tensor)
            labels = torch.from_numpy(same).to(device)
            loss = contrastive_loss(first_embedding, second_embedding, labels, args.margin)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        dev_eer = development_eer(model, data["train"], dev_ids, device, rng)
        marker = ""
        if dev_eer < best_eer:
            best_eer = dev_eer
            best_state = copy.deepcopy(model.state_dict())
            marker = " <- best"
        print(
            f"epoch {epoch:02d}/{args.epochs} | contrastive loss={np.mean(losses):.4f} "
            f"| external dev EER={dev_eer:.2f}% | {time.time() - started:.0f}s{marker}"
        )
    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")
    model.load_state_dict(best_state)
    print(f"[model] selected on external development identities; EER={best_eer:.2f}%")

    gallery_ids = data["cohort"]
    template_embeddings = np.stack(
        [embed(model, data["templates"][pid], device) for pid in gallery_ids]
    )
    flat_templates = template_embeddings.reshape(-1, template_embeddings.shape[-1])
    prototypes = template_embeddings.mean(axis=1)
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    score_rows = []
    for partition in ("val", "test"):
        arrays, _, _ = data[partition]
        window_embeddings = embed(model, arrays, device)
        all_template_distances = 1 - window_embeddings @ flat_templates.T
        all_template_distances = all_template_distances.reshape(
            len(arrays), len(gallery_ids), -1
        )
        score_rows.append(
            (
                partition,
                1 - window_embeddings @ prototypes.T,
                all_template_distances.min(axis=2),
            )
        )

    results = []
    for scorer_index, scorer in enumerate(("prototype", "min_of_8")):
        scores = {
            partition: values[scorer_index]
            for partition, *values in score_rows
        }
        results.extend(evaluate_scores(data, scores, scorer, args.block_sizes))
    results_frame = pd.DataFrame(results)
    output = os.path.abspath(args.results)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    results_frame.to_csv(output, index=False)
    pd.set_option("display.float_format", lambda value: f"{value:.2f}")
    print("\nHeld-out chronological Session-2 test results (threshold set on validation):")
    print(results_frame.to_string(index=False))
    print(f"\nSaved aggregate results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="use synthetic data for a smoke test")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-pairs", type=int, default=64)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument(
        "--feature-mode",
        choices=("znorm_magnitude", "znorm_xyz", "dynamic_xyz"),
        default="znorm_magnitude",
    )
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--results", default="results/siamese/siamese_results.csv")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
