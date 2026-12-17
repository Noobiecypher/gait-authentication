"""Identity-disjoint cross-session CV for the CNN gait embedding.

Each outer fold holds out identities completely. The encoder trains on both
sessions of the remaining training identities; a disjoint development group
selects the epoch using Session-1 enrollment -> Session-2 validation. The outer
fold then uses its own Session-1 gallery, Session-2 validation for threshold
calibration, and later Session-2 test windows for reporting.

Example:
    python cross_session_embedding_cv.py --feature-mode znorm_xyz --folds 5 --baseline-scores results/scores/scores.npz

This is substantially more compute than train_embedding.py. PyTorch CPU runs
can take hours; reduce --epochs for an initial experiment.
"""
import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch

from artifact_paths import EMBEDDING_RESULTS_DIR, SCORES_DIR, ensure_parent
from multi_window_fusion import eer_threshold, make_blocks, run
from train_embedding import Embedder, CosFaceHead, augment, embed


def load_cohort(feature_mode):
    from src.data_loader import load_manifest
    from src.preprocessing import get_expanded_processed_data_dir
    from src.segmentation import extract_windows_from_segment
    from src.experiments import transform_window_features, partition_enrol_val_test

    manifest = load_manifest()
    rp = manifest[manifest["placement"] == "RP"]
    s1 = set(rp[rp["session_int"] == 1]["participant_id"])
    s2 = set(rp[rp["session_int"] == 2]["participant_id"])
    ids = sorted(s1 & s2)
    if len(ids) != 55:
        raise RuntimeError(f"Expected 55 cross-session RP identities, found {len(ids)}.")

    processed_dir = get_expanded_processed_data_dir()
    if not os.path.isdir(processed_dir):
        raise FileNotFoundError(f"Processed data directory missing: {processed_dir}")
    files = os.listdir(processed_dir)
    raw = []
    for pid in ids:
        for session in (1, 2):
            prefix = f"sub{pid}-rp-s{session}_"
            for name in sorted(f for f in files if f.startswith(prefix)):
                df = pd.read_csv(os.path.join(processed_dir, name))
                raw.extend(extract_windows_from_segment(df, window_size=400, step_size=200))

    windows = transform_window_features(raw, feature_mode=feature_mode)
    enrol, val, test = partition_enrol_val_test(windows, val_ratio=0.5)
    all_by_id = {pid: {1: [], 2: []} for pid in ids}
    for w in windows:
        all_by_id[w.participant_id][int(w.session)].append(np.asarray(w.data, dtype=np.float32))

    data = {"ids": ids, "train_sessions": {}, "templates": {}, "val": {}, "test": {}}
    for pid in ids:
        if not enrol[pid] or not val[pid] or not test[pid]:
            raise RuntimeError(f"Participant {pid} lacks enrollment, validation, or test windows.")
        s1w = enrol[pid]
        selected = s1w if len(s1w) < 8 else [s1w[i] for i in np.linspace(0, len(s1w)-1, 8, dtype=int)]
        data["templates"][pid] = np.stack([np.asarray(w.data, dtype=np.float32) for w in selected])
        data["train_sessions"][pid] = {
            session: np.stack(session_windows)
            for session, session_windows in all_by_id[pid].items()
            if session_windows
        }
        if set(data["train_sessions"][pid]) != {1, 2}:
            raise RuntimeError(f"Participant {pid} needs windows from both sessions for CV training.")
        data["val"][pid] = _flatten_person_windows(val[pid])
        data["test"][pid] = _flatten_person_windows(test[pid])
    print(f"[data] {len(ids)} cross-session identities | mode={feature_mode} | "
          f"{sum(sum(len(x) for x in v.values()) for v in data['train_sessions'].values())} windows")
    return data


def _flatten_person_windows(windows):
    arr = np.stack([np.asarray(w.data, dtype=np.float32) for w in windows])
    return arr, np.arange(len(arr), dtype=float)


def _rotation_matrix(rng, max_angle_deg=12.0):
    """Small random 3D rotation to emulate a phone being reinserted differently."""
    axis = rng.normal(size=3)
    axis /= max(np.linalg.norm(axis), 1e-12)
    angle = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def synthesize_session(windows, rng):
    """Create a labeled virtual session from training windows only.

    A virtual session shares a cadence shift, channel gains/biases, and phone
    rotation across all windows; per-window timing jitter and sensor noise add
    modest local variation. This creates correlated session-style variation,
    not new independent recordings or participants.
    """
    source = np.asarray(windows, dtype=np.float32)
    n, length, channels = source.shape
    gain = rng.uniform(0.85, 1.15, size=channels).astype(np.float32)
    bias = rng.normal(0.0, 0.04, size=channels).astype(np.float32)
    cadence = rng.uniform(0.92, 1.08)
    rotation = _rotation_matrix(rng) if channels == 3 else None
    center = (length - 1) / 2
    out = np.empty_like(source)
    time_idx = np.arange(length, dtype=np.float32)
    for i, window in enumerate(source):
        scale = cadence * rng.uniform(0.98, 1.02)
        positions = np.clip(center + (time_idx - center) * scale, 0, length - 1)
        warped = np.stack([np.interp(positions, time_idx, window[:, c])
                           for c in range(channels)], axis=1)
        if rotation is not None:
            warped = warped @ rotation.T
        noise_scale = rng.uniform(0.015, 0.05)
        noise = rng.normal(0.0, noise_scale, size=warped.shape).astype(np.float32)
        out[i] = warped * gain + bias + noise
    return out


def fit_model(data, train_ids, dev_ids, args, device, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    x_parts, y_parts = [], []
    for i, pid in enumerate(train_ids):
        for session_windows in data["train_sessions"][pid].values():
            x_parts.append(session_windows)
            y_parts.append(np.full(len(session_windows), i, dtype=np.int64))
            for _ in range(args.synthetic_sessions):
                virtual = synthesize_session(session_windows, rng)
                x_parts.append(virtual)
                y_parts.append(np.full(len(virtual), i, dtype=np.int64))
    xtrain = np.concatenate(x_parts)
    ytrain = np.concatenate(y_parts)
    model = Embedder(xtrain.shape[2], args.emb, args.width).to(device)
    if args.objective == "cross_session_supcon" and args.synthetic_sessions:
        raise ValueError("Set --synthetic-sessions 0 for SupCon; it samples real paired sessions directly.")
    head = CosFaceHead(args.emb, len(train_ids)).to(device) if args.objective == "cosface" else None
    params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    optimizer = torch.optim.AdamW(params,
                                  lr=args.lr, weight_decay=1e-4)
    effective_batch = (args.batch if args.objective == "cosface" else
                       min(args.batch_identities, len(train_ids)) * 2 * args.samples_per_session)
    steps = max(1, int(np.ceil(len(xtrain) / effective_batch)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps)

    # Development score is protocol-matched: S1 templates -> S2 validation.
    best_eer, best_state = np.inf, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if head is not None:
            head.train()
        order = rng.permutation(len(xtrain))
        loss_sum = 0.0
        for step in range(steps):
            if args.objective == "cosface":
                idx = order[step * args.batch:(step + 1) * args.batch]
                xb = torch.from_numpy(xtrain[idx]).permute(0, 2, 1)
                yb = torch.from_numpy(ytrain[idx])
            else:
                # P identities x 2 real sessions x K windows. Every anchor has
                # positives from its other session in this same batch.
                p_count = min(args.batch_identities, len(train_ids))
                selected_ids = rng.choice(train_ids, size=p_count, replace=False)
                batch_windows, batch_labels = [], []
                for label, pid in enumerate(selected_ids):
                    for session in (1, 2):
                        session_data = data["train_sessions"][int(pid)][session]
                        sample_idx = rng.choice(
                            len(session_data), size=args.samples_per_session,
                            replace=len(session_data) < args.samples_per_session)
                        batch_windows.extend(session_data[sample_idx])
                        batch_labels.extend([label] * args.samples_per_session)
                xb = torch.from_numpy(np.asarray(batch_windows, dtype=np.float32)).permute(0, 2, 1)
                yb = torch.tensor(batch_labels, dtype=torch.long)
            if not args.no_aug:
                xb = augment(xb)
            z = model(xb.to(device))
            if args.objective == "cosface":
                loss = head(z, yb.to(device))
            else:
                loss = supervised_contrastive_loss(z, yb.to(device), args.temperature)
            optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
            loss_sum += loss.item()

        dev_gallery = dev_ids
        devD, dev_owner, dev_time = score_part(model, data, dev_ids, "val", device, "prototype")
        gen, imp = make_blocks(devD, dev_owner, dev_time, dev_gallery,
                               args.select_k, args.stride)
        _, far, frr = eer_threshold(gen, imp)
        dev_eer = 100 * (far + frr) / 2
        flag = ""
        if dev_eer < best_eer:
            best_eer = dev_eer
            best_state = copy.deepcopy(model.state_dict())
            flag = " <- best"
        print(f"    epoch {epoch:02d}/{args.epochs} loss={loss_sum / steps:.4f} "
              f"dev cross-session EER={dev_eer:.2f}% ({time.time()-t0:.0f}s){flag}", flush=True)

    if best_state is None:
        raise RuntimeError("No checkpoint selected during development.")
    model.load_state_dict(best_state)
    print(f"    selected development EER={best_eer:.2f}%")
    return model


@torch.no_grad()
def score_part(model, data, ids, part, device, scorer):
    gallery_templates = np.stack([embed(model, data["templates"][p], device) for p in ids])
    proto = gallery_templates.mean(axis=1)
    proto /= np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)
    flat_templates = gallery_templates.reshape(-1, gallery_templates.shape[-1])
    arrs, owner, times = [], [], []
    for pid in ids:
        x, ts = data[part][pid]
        arrs.append(x); owner.extend([pid] * len(x)); times.extend(ts)
    arrs = np.concatenate(arrs)
    windows = embed(model, arrs, device)
    if scorer == "prototype":
        distances = 1.0 - windows @ proto.T
    else:
        distances = (1.0 - windows @ flat_templates.T).reshape(len(windows), len(ids), -1).min(axis=2)
    return distances.astype(np.float32), np.asarray(owner), np.asarray(times, dtype=float)


def per_person_balanced_accuracy(D, owner, times, ids, k, stride, threshold):
    col = {pid: j for j, pid in enumerate(ids)}
    rows = []
    for pid in ids:
        idx = np.where(owner == pid)[0]
        idx = idx[np.argsort(times[idx])][::stride]
        nblocks = len(idx) // k
        if not nblocks:
            continue
        blocks = D[idx[:nblocks*k]].reshape(nblocks, k, -1).mean(axis=1)
        gen = blocks[:, col[pid]]
        imp = np.delete(blocks, col[pid], axis=1).ravel()
        far = np.mean(imp <= threshold)
        frr = np.mean(gen > threshold)
        rows.append({"participant_id": pid, "test_FAR_pct": 100*far,
                     "test_FRR_pct": 100*frr,
                     "test_balanced_acc_pct": 100*(1-(far+frr)/2)})
    return rows


def bootstrap_ci(values, rng, n_boot=10000):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.mean(values)), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def paired_bootstrap_ci(differences, rng, n_boot=10000):
    differences = np.asarray(differences, dtype=float)
    samples = rng.choice(differences, size=(n_boot, len(differences)), replace=True).mean(axis=1)
    return (float(np.mean(differences)), float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)))


def supervised_contrastive_loss(embeddings, labels, temperature=0.1):
    """Pull same-identity embeddings together, including cross-session pairs."""
    z = torch.nn.functional.normalize(embeddings, dim=1)
    logits = (z @ z.T) / temperature
    n = len(labels)
    self_mask = torch.eye(n, dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~self_mask
    logits = logits.masked_fill(self_mask, torch.finfo(logits.dtype).min)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    counts = positives.sum(dim=1)
    if torch.any(counts == 0):
        raise RuntimeError("Each SupCon anchor must have at least one same-identity positive.")
    return -((log_prob * positives).sum(dim=1) / counts).mean()


def run_cv(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[device] {device}; folds={args.folds}; epochs={args.epochs}; objective={args.objective}; "
          f"synthetic sessions per real training session={args.synthetic_sessions}")
    data = load_cohort(args.feature_mode)
    ids = np.array(data["ids"])
    rng.shuffle(ids)
    folds = np.array_split(ids, args.folds)
    score_payload = {"feature_mode": np.array(args.feature_mode),
                     "objective": np.array(args.objective),
                     "synthetic_sessions_per_real_session": np.array(args.synthetic_sessions)}
    person_rows, summary_rows = [], []
    baseline = dict(np.load(args.baseline_scores, allow_pickle=True)) if args.baseline_scores else None

    for fold_num, held_ids_arr in enumerate(folds, 1):
        held_ids = list(map(int, held_ids_arr))
        remain = [int(pid) for pid in ids if int(pid) not in set(held_ids)]
        split_rng = np.random.default_rng(args.seed + fold_num)
        split_rng.shuffle(remain)
        n_dev = max(4, int(round(args.dev_frac * len(remain))))
        n_dev = min(n_dev, len(remain) - 4)
        dev_ids, train_ids = remain[:n_dev], remain[n_dev:]
        print(f"[fold {fold_num}/{args.folds}] train={len(train_ids)} dev={len(dev_ids)} "
              f"held-out={len(held_ids)}")
        model = fit_model(data, train_ids, dev_ids, args, device, args.seed + fold_num)

        model_scores = {}
        for scorer in ("prototype", "min8"):
            valD, val_owner, val_time = score_part(model, data, held_ids, "val", device, scorer)
            testD, test_owner, test_time = score_part(model, data, held_ids, "test", device, scorer)
            model_scores[scorer] = (valD, val_owner, val_time, testD, test_owner, test_time)
            prefix = f"fold{fold_num}_{scorer}_"
            score_payload.update({prefix+"gallery_ids": np.asarray(held_ids),
                                  prefix+"val_D": valD, prefix+"val_owner": val_owner,
                                  prefix+"val_time": val_time, prefix+"test_D": testD,
                                  prefix+"test_owner": test_owner, prefix+"test_time": test_time})

        if baseline is not None:
            b_gallery = list(map(int, baseline["gallery_ids"]))
            bcols = [b_gallery.index(pid) for pid in held_ids]
            for part in ("val", "test"):
                row_order = []
                for pid in held_ids:
                    idx = np.flatnonzero(baseline[f"{part}_owner"] == pid)
                    row_order.extend(idx[np.argsort(baseline[f"{part}_time"][idx])])
                row_order = np.asarray(row_order, dtype=int)
                # Verify row ownership/time match rebuilt windows before scoring.
                bo = baseline[f"{part}_owner"][row_order]
                bt = baseline[f"{part}_time"][row_order]
                rebuilt = model_scores["prototype"]
                ref_o, ref_t = (rebuilt[1], rebuilt[2]) if part == "val" else (rebuilt[4], rebuilt[5])
                if not np.array_equal(bo, ref_o) or not np.allclose(bt, ref_t):
                    raise RuntimeError(f"{part} rows in {args.baseline_scores} do not align with rebuilt fold windows.")
                key = f"{part}_D"
                bD = baseline[key][row_order][:, bcols]
                score_payload[f"fold{fold_num}_DTW_{key}"] = bD

        scorer_inputs = {name: vals for name, vals in model_scores.items()}
        if baseline is not None:
            bval = score_payload[f"fold{fold_num}_DTW_val_D"]
            btest = score_payload[f"fold{fold_num}_DTW_test_D"]
            scorer_inputs["DTW"] = (bval, model_scores["prototype"][1], model_scores["prototype"][2],
                                     btest, model_scores["prototype"][4], model_scores["prototype"][5])

        for scorer, vals in scorer_inputs.items():
            valD, vo, vt, testD, to, tt = vals
            for k in args.ks:
                vg, vi = make_blocks(valD, vo, vt, held_ids, k, args.stride)
                threshold, vfar, vfrr = eer_threshold(vg, vi)
                tg, ti = make_blocks(testD, to, tt, held_ids, k, args.stride)
                tfar, tfrr = float(np.mean(ti <= threshold)), float(np.mean(tg > threshold))
                summary_rows.append({"fold": fold_num, "objective": args.objective,
                                     "scorer": scorer, "k": k,
                                     "seconds_of_walking": (k-1)*args.stride*2+4,
                                     "val_EER_pct": 100*(vfar+vfrr)/2,
                                     "test_FAR_pct": 100*tfar, "test_FRR_pct": 100*tfrr,
                                     "test_balanced_acc_pct": 100*(1-(tfar+tfrr)/2),
                                     "n_test_people": len(held_ids)})
                person_rows.extend({"fold": fold_num, "scorer": scorer, "k": k, **row}
                                   for row in per_person_balanced_accuracy(testD, to, tt, held_ids,
                                                                           k, args.stride, threshold))
        print(f"[fold {fold_num}] complete")

    detail = pd.DataFrame(person_rows)
    folds_df = pd.DataFrame(summary_rows)
    detail.to_csv(ensure_parent(args.participant_results), index=False)
    folds_df.to_csv(ensure_parent(args.fold_results), index=False)

    aggregate = []
    ci_rng = np.random.default_rng(args.seed + 500)
    for (scorer, k), group in detail.groupby(["scorer", "k"]):
        mean, low, high = bootstrap_ci(group["test_balanced_acc_pct"].to_numpy(), ci_rng, args.bootstrap)
        micro = folds_df[(folds_df.scorer == scorer) & (folds_df.k == k)]["test_balanced_acc_pct"].mean()
        aggregate.append({"objective": args.objective, "scorer": scorer, "k": k,
                          "walking_seconds": (k-1)*args.stride*2+4,
                          "macro_test_balanced_acc_pct": mean, "bootstrap_95_low": low,
                          "bootstrap_95_high": high, "mean_fold_micro_balanced_acc_pct": micro,
                          "n_people": len(group)})
    agg = pd.DataFrame(aggregate).sort_values(["k", "scorer"])
    agg.to_csv(ensure_parent(args.results), index=False)
    comparisons = []
    if "DTW" in set(detail["scorer"]):
        for k, group in detail.groupby("k"):
            pivot = group.pivot(index="participant_id", columns="scorer",
                                values="test_balanced_acc_pct")
            for scorer in ("prototype", "min8"):
                if scorer not in pivot or "DTW" not in pivot:
                    continue
                diff = (pivot[scorer] - pivot["DTW"]).dropna().to_numpy()
                mean, low, high = paired_bootstrap_ci(diff, ci_rng, args.bootstrap)
                comparisons.append({"comparison": f"CNN {scorer} minus DTW", "k": k,
                                    "mean_paired_delta_pp": mean,
                                    "bootstrap_95_low_pp": low,
                                    "bootstrap_95_high_pp": high,
                                    "n_people": len(diff)})
        pd.DataFrame(comparisons).to_csv(ensure_parent(args.comparison_results), index=False)
    np.savez_compressed(ensure_parent(args.scores_out), **score_payload)
    print("\nParticipant-macro results with participant-bootstrap 95% CIs:")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if comparisons:
        print("\nPaired participant-bootstrap differences from DTW (percentage points):")
        print(pd.DataFrame(comparisons).to_string(index=False,
                                                  float_format=lambda x: f"{x:.2f}"))
    saved = [args.results, args.participant_results, args.fold_results, args.scores_out]
    if comparisons:
        saved.append(args.comparison_results)
    print("\nSaved " + ", ".join(saved))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--emb", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--dev-frac", type=float, default=0.2)
    parser.add_argument("--select-k", type=int, default=5,
                        help="Block size used for protocol-matched development checkpoint selection.")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--feature-mode", choices=("znorm_magnitude", "znorm_xyz", "dynamic_xyz"),
                        default="znorm_xyz")
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--synthetic-sessions", type=int, default=0,
                        help="Training-only virtual session variants per real training session (default: 0).")
    parser.add_argument("--objective", choices=("cosface", "cross_session_supcon"),
                        default="cosface",
                        help="CosFace classifier or supervised contrastive loss with paired-session batches.")
    parser.add_argument("--batch-identities", type=int, default=16,
                        help="Identities sampled per supervised-contrastive batch.")
    parser.add_argument("--samples-per-session", type=int, default=2,
                        help="Windows sampled per identity from each session per contrastive batch.")
    parser.add_argument("--temperature", type=float, default=0.1,
                        help="Temperature for the supervised-contrastive loss.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--baseline-scores", default=None,
                        help="Optional scores.npz; enables fold-matched DTW comparison (magnitude baseline).")
    parser.add_argument("--results", default=str(EMBEDDING_RESULTS_DIR / "cross_session_cv_results.csv"))
    parser.add_argument("--participant-results",
                        default=str(EMBEDDING_RESULTS_DIR / "cross_session_cv_participants.csv"))
    parser.add_argument("--fold-results", default=str(EMBEDDING_RESULTS_DIR / "cross_session_cv_folds.csv"))
    parser.add_argument("--comparison-results",
                        default=str(EMBEDDING_RESULTS_DIR / "cross_session_cv_comparisons.csv"))
    parser.add_argument("--scores-out", default=str(SCORES_DIR / "cross_session_cv_scores.npz"))
    args = parser.parse_args()
    if args.folds < 3 or args.epochs < 1 or args.batch < 2 or args.select_k < 1 or args.stride < 1:
        parser.error("folds must be >=3; epochs, select-k, and stride >=1; batch >=2")
    if args.folds > 10:
        parser.error("folds must be <=10 to retain enough identities per training fold")
    if not 0 < args.dev_frac < 1:
        parser.error("--dev-frac must be between 0 and 1")
    if args.synthetic_sessions < 0:
        parser.error("--synthetic-sessions must be >= 0")
    if args.batch_identities < 2 or args.samples_per_session < 1 or args.temperature <= 0:
        parser.error("SupCon requires batch-identities >=2, samples-per-session >=1, and temperature >0")
    if not args.ks or any(k < 1 for k in args.ks):
        parser.error("all --ks values must be positive")
    if args.bootstrap < 100:
        parser.error("use at least 100 bootstrap resamples")
    run_cv(args)


if __name__ == "__main__":
    main()
