"""Compare same-session and cross-session gait verification under matched DTW rules.

Same-session: first 50% of Session 1 for enrollment, next 25% for threshold
calibration, final 25% for test. Cross-session: Session 1 for enrollment, the
first half of Session 2 for calibration, and the second half for test.

Both use 8 spread templates, z-normalized magnitude, 4 s windows, 50% overlap,
DTW radius 30, and block sizes k=1/5/10. Cross-session scores are loaded from
scores.npz and checked against the windows rebuilt from processed data. Same-
session scores are computed with the existing permanent-gallery DTW routine.

Run from the project root:
    python session_drift_diagnostics.py --scores results/scores/scores.npz
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from multi_window_fusion import make_blocks, run
from src.adaptive_stream_validation import precompute_all_permanent_distances
from src.data_loader import load_manifest
from src.preprocessing import get_expanded_processed_data_dir
from src.segmentation import extract_windows_from_segment
from src.experiments import transform_window_features, partition_enrol_val_test


def _spread_templates(windows, count=8):
    if not windows:
        raise RuntimeError("Cannot build an enrollment gallery from empty windows.")
    selected = windows if len(windows) < count else [
        windows[i] for i in np.linspace(0, len(windows)-1, count, dtype=int)
    ]
    return [w.data for w in selected]


def _flat(windows_by_pid, ids):
    flat, owners, times = [], [], []
    for pid in ids:
        wins = windows_by_pid[pid]
        for i, win in enumerate(wins):
            flat.append(win)
            owners.append(pid)
            times.append(i)
    return flat, np.asarray(owners), np.asarray(times, dtype=float)


def _within_session_split(windows, val_fraction=0.25):
    """Sequential 50/25/25 split with one-window gaps at boundaries.

    One 4-second window is skipped at each boundary because consecutive windows
    start 2 seconds apart and therefore share half their raw samples.
    """
    n = len(windows)
    enrol_end = int(n * 0.50)
    val_end = int(n * 0.75)
    enrol = windows[:enrol_end]
    val = windows[enrol_end + 1:val_end]
    test = windows[val_end + 1:]
    if len(enrol) < 8 or not val or not test:
        raise RuntimeError(f"Too few Session-1 windows for same-session split (n={n}).")
    return enrol, val, test


def _window_stats(windows):
    cadence, energy = [], []
    for win in windows:
        sig = np.asarray(win.magnitude, dtype=np.float64)
        sig = sig - sig.mean()
        freqs = np.fft.rfftfreq(len(sig), d=0.01)
        power = np.abs(np.fft.rfft(sig)) ** 2
        band = (freqs >= 0.7) & (freqs <= 3.5)
        if np.any(band) and np.max(power[band]) > 0:
            cadence.append(float(freqs[band][np.argmax(power[band])]))
        energy.append(float(np.sqrt(np.mean(sig ** 2))))
    return (float(np.median(cadence)) if cadence else np.nan,
            float(np.median(energy)) if energy else np.nan)


def _assert_rows(expected_owner, expected_time, actual_owner, actual_time, name):
    if not np.array_equal(expected_owner, actual_owner) or not np.allclose(expected_time, actual_time):
        raise RuntimeError(
            f"{name} rows in the scores file do not align with rebuilt processed windows. "
            "Regenerate scores.npz with dump_scores.py before running this diagnostic."
        )


def _scores_for_windows(templates, query_windows, owners, times, gallery_ids, workers):
    rows = precompute_all_permanent_distances(
        permanent_templates_dict=templates,
        all_val_windows=query_windows,
        window_radius=30,
        norm_mode="sum_lengths",
        n_workers=workers,
    )
    D = np.stack([rows[pid] for pid in gallery_ids], axis=1)
    return {"gallery_ids": np.asarray(gallery_ids), "val_D": D, "test_D": D,
            "val_owner": owners, "test_owner": owners,
            "val_time": times, "test_time": times}


def run_analysis(args):
    manifest = load_manifest()
    rp = manifest[manifest["placement"] == "RP"]
    s1_ids = set(rp.loc[rp["session_int"] == 1, "participant_id"])
    s2_ids = set(rp.loc[rp["session_int"] == 2, "participant_id"])
    ids = sorted(s1_ids & s2_ids)
    if len(ids) != 55:
        raise RuntimeError(f"Expected the 55-person RP cohort, found {len(ids)}.")

    processed_dir = get_expanded_processed_data_dir()
    files = os.listdir(processed_dir)
    raw = []
    for pid in ids:
        for session in (1, 2):
            prefix = f"sub{pid}-rp-s{session}_"
            for name in sorted(f for f in files if f.startswith(prefix)):
                frame = pd.read_csv(os.path.join(processed_dir, name))
                raw.extend(extract_windows_from_segment(frame, window_size=400, step_size=200))
    windows = transform_window_features(raw, feature_mode="znorm_magnitude")

    by_pid_session = {pid: {1: [], 2: []} for pid in ids}
    for win in windows:
        by_pid_session[win.participant_id][win.session].append(win)

    _, cross_val, cross_test = partition_enrol_val_test(windows, val_ratio=0.5)
    cross_val_wins, cross_val_owner, cross_val_time = _flat(cross_val, ids)
    cross_test_wins, cross_test_owner, cross_test_time = _flat(cross_test, ids)

    score = dict(np.load(args.scores, allow_pickle=True))
    if not np.array_equal(score["gallery_ids"], np.asarray(ids)):
        raise RuntimeError("scores.npz gallery_ids differ from the rebuilt 55-person cohort.")
    _assert_rows(cross_val_owner, cross_val_time, score["val_owner"], score["val_time"], "cross-session val")
    _assert_rows(cross_test_owner, cross_test_time, score["test_owner"], score["test_time"], "cross-session test")
    same_templates, same_val, same_test = {}, {}, {}
    stat_rows = []
    for pid in ids:
        s1wins = by_pid_session[pid][1]
        s2wins = by_pid_session[pid][2]
        same_enrol, same_val[pid], same_test[pid] = _within_session_split(s1wins)
        same_templates[pid] = _spread_templates(same_enrol)
        s1_cad, s1_energy = _window_stats(s1wins)
        s2_cad, s2_energy = _window_stats(s2wins)
        stat_rows.append({"participant_id": pid,
                          "s1_windows": len(s1wins), "s2_windows": len(s2wins),
                          "s1_median_cadence_hz": s1_cad,
                          "s2_median_cadence_hz": s2_cad,
                          "cadence_delta_hz_s2_minus_s1": s2_cad-s1_cad,
                          "cadence_change_pct": 100*(s2_cad-s1_cad)/s1_cad if s1_cad else np.nan,
                          "s1_median_dynamic_energy": s1_energy,
                          "s2_median_dynamic_energy": s2_energy,
                          "energy_change_pct": 100*(s2_energy-s1_energy)/s1_energy if s1_energy else np.nan})

    # Use the same S1 enrollment segment/templates in both conditions. This
    # avoids attributing a gallery-size or enrollment-coverage difference to drift.
    cross_templates = same_templates
    print(f"[cross-session] computing DTW scores for {len(cross_val_wins)} validation and "
          f"{len(cross_test_wins)} test windows against the matched Session-1 galleries...")
    cross_val_scores = _scores_for_windows(cross_templates, cross_val_wins,
                                           cross_val_owner, cross_val_time, ids, args.workers)
    cross_test_scores = _scores_for_windows(cross_templates, cross_test_wins,
                                            cross_test_owner, cross_test_time, ids, args.workers)
    cross_data = {"gallery_ids": np.asarray(ids),
                  "val_D": cross_val_scores["val_D"], "test_D": cross_test_scores["test_D"],
                  "val_owner": cross_val_owner, "test_owner": cross_test_owner,
                  "val_time": cross_val_time, "test_time": cross_test_time}

    same_val_wins, same_val_owner, same_val_time = _flat(same_val, ids)
    same_test_wins, same_test_owner, same_test_time = _flat(same_test, ids)
    print(f"[same-session] computing DTW scores for {len(same_val_wins)} validation and "
          f"{len(same_test_wins)} test windows against {len(ids)} galleries...")
    same_val_scores = _scores_for_windows(same_templates, same_val_wins,
                                          same_val_owner, same_val_time, ids, args.workers)
    same_test_scores = _scores_for_windows(same_templates, same_test_wins,
                                           same_test_owner, same_test_time, ids, args.workers)
    same_data = {"gallery_ids": np.asarray(ids),
                 "val_D": same_val_scores["val_D"], "test_D": same_test_scores["test_D"],
                 "val_owner": same_val_owner, "test_owner": same_test_owner,
                 "val_time": same_val_time, "test_time": same_test_time}

    comparison_rows = []
    per_user_rows = []
    for condition, data in (("same_session", same_data), ("cross_session", cross_data)):
        result = run(data, args.ks, stride=2)
        for row in result.to_dict("records"):
            comparison_rows.append({"condition": condition, **row})
        for k in args.ks:
            val_gen, val_imp = make_blocks(data["val_D"], data["val_owner"], data["val_time"],
                                           data["gallery_ids"], k, 2)
            threshold = np.unique(np.concatenate([val_gen, val_imp]))
            frr = 1 - np.searchsorted(np.sort(val_gen), threshold, side="right") / len(val_gen)
            far = np.searchsorted(np.sort(val_imp), threshold, side="right") / len(val_imp)
            eer_i = int(np.argmin(np.abs(far-frr)))
            threshold = float(threshold[eer_i])
            d = data["test_D"]
            owner = data["test_owner"]
            time = data["test_time"]
            col = {pid: j for j, pid in enumerate(ids)}
            for pid in ids:
                idx = np.flatnonzero(owner == pid)
                idx = idx[np.argsort(time[idx])][::2]
                nblocks = len(idx) // k
                if not nblocks:
                    continue
                blocks = d[idx[:nblocks*k]].reshape(nblocks, k, -1).mean(axis=1)
                genuine = blocks[:, col[pid]]
                impostor = np.delete(blocks, col[pid], axis=1).ravel()
                far_user = np.mean(impostor <= threshold)
                frr_user = np.mean(genuine > threshold)
                per_user_rows.append({"condition": condition, "participant_id": pid, "k": k,
                                      "test_threshold": threshold,
                                      "median_genuine_test_score": float(np.median(genuine)),
                                      "median_impostor_test_score": float(np.median(impostor)),
                                      "test_FAR_pct": 100*far_user,
                                      "test_FRR_pct": 100*frr_user,
                                      "test_balanced_acc_pct": 100*(1-(far_user+frr_user)/2)})

    metrics = pd.DataFrame(comparison_rows)
    participants = pd.DataFrame(per_user_rows)
    stats = pd.DataFrame(stat_rows)
    # Summarize paired changes at the user's level for each walking duration.
    merged = participants.pivot(index=["participant_id", "k"], columns="condition",
                                values="test_balanced_acc_pct").reset_index()
    merged = merged.rename(columns={"same_session": "same_session_balanced_acc_pct",
                                    "cross_session": "cross_session_balanced_acc_pct"})
    merged["same_minus_cross_balanced_acc_pp"] = (
        merged["same_session_balanced_acc_pct"] - merged["cross_session_balanced_acc_pct"])
    stats = stats.merge(merged, on="participant_id", how="left")
    # Add per-person genuine DTW score change from identical evaluation block sizes.
    genuine = participants.pivot(index=["participant_id", "k"], columns="condition",
                                 values="median_genuine_test_score").reset_index()
    genuine = genuine.rename(columns={"same_session": "same_session_genuine_dtw_median",
                                      "cross_session": "cross_session_genuine_dtw_median"})
    genuine["cross_minus_same_genuine_dtw"] = (
        genuine["cross_session_genuine_dtw_median"] - genuine["same_session_genuine_dtw_median"])
    stats = stats.merge(genuine, on=["participant_id", "k"], how="left")

    metrics.to_csv(ensure_parent(args.results), index=False)
    stats.to_csv(ensure_parent(args.participant_results), index=False)
    participants.to_csv(ensure_parent(args.user_metrics), index=False)
    print("\nSame-session versus cross-session test metrics:")
    cols = ["condition", "k", "val_EER_pct", "test_FAR_pct", "test_FRR_pct", "test_balanced_acc_pct", "test_diag_EER_pct"]
    print(metrics[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nParticipant-level cadence, signal energy, and verification diagnostics saved.")
    print(f"Saved {args.results}, {args.participant_results}, {args.user_metrics}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", default=str(SCORES_DIR / "scores.npz"),
                        help="Existing scores.npz used to verify window alignment")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--results", default=str(ANALYSIS_DIR / "session_drift_comparison.csv"))
    parser.add_argument("--participant-results",
                        default=str(ANALYSIS_DIR / "session_drift_participants.csv"))
    parser.add_argument("--user-metrics", default=str(ANALYSIS_DIR / "session_drift_user_metrics.csv"))
    args = parser.parse_args()
    if args.workers < 1 or not args.ks or any(k < 1 for k in args.ks):
        parser.error("workers and all k values must be positive")
    run_analysis(args)


if __name__ == "__main__":
    main()
