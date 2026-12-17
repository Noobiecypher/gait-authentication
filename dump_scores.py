"""
dump_scores.py  --  save the DTW distance matrices needed by multi_window_fusion.py

Put this file in the project root (next to main.py) and run:
    python dump_scores.py

It repeats the data loading, partitioning and permanent-gallery construction of
src/adaptive_stream_validation.py (same window size, features and templates),
then computes each window's distance to all 55 galleries for BOTH the
validation and the test partition. Output: results/scores/scores.npz

NOTE: the test windows are only scored here, to apply a threshold that was
already frozen on validation. Do not tune anything on them.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from artifact_paths import SCORES_DIR, ensure_parent

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_manifest
from src.preprocessing import get_expanded_processed_data_dir
from src.segmentation import extract_windows_from_segment
from src.experiments import transform_window_features, partition_enrol_val_test
from src.adaptive_stream_validation import precompute_all_permanent_distances


def main(n_workers: int = 8, out_path: str = str(SCORES_DIR / "scores.npz")):
    t0 = time.time()

    # --- same cohort selection as adaptive_stream_validation.py ---
    manifest = load_manifest()
    rp_all = manifest[manifest["placement"] == "RP"]
    pids_s1 = set(rp_all[rp_all["session_int"] == 1]["participant_id"])
    pids_s2 = set(rp_all[rp_all["session_int"] == 2]["participant_id"])
    cohort_pids = sorted(pids_s1 & pids_s2)
    assert len(cohort_pids) == 55, len(cohort_pids)

    exp_dir = get_expanded_processed_data_dir()
    all_files = os.listdir(exp_dir)

    raw_windows = []
    for p in cohort_pids:
        for s in (1, 2):
            prefix = f"sub{p}-rp-s{s}_"
            for sf in sorted(f for f in all_files if f.startswith(prefix)):
                df = pd.read_csv(os.path.join(exp_dir, sf))
                raw_windows.extend(
                    extract_windows_from_segment(df, window_size=400, step_size=200))

    windows = transform_window_features(raw_windows, feature_mode="znorm_magnitude")
    enrol_dict, val_dict, test_dict = partition_enrol_val_test(windows, val_ratio=0.50)

    # --- same permanent galleries: 8 stratified Session-1 templates ---
    templates = {}
    for pid in cohort_pids:
        s1 = enrol_dict[pid]
        sel = s1 if len(s1) < 8 else [s1[i] for i in np.linspace(0, len(s1) - 1, 8, dtype=int)]
        templates[pid] = [w.data for w in sel]

    out = {"gallery_ids": np.array(cohort_pids)}
    for part, wdict in (("val", val_dict), ("test", test_dict)):
        flat, owner, order = [], [], []
        for pid in cohort_pids:
            for i, w in enumerate(wdict[pid]):   # list order = chronological order
                flat.append(w)
                owner.append(pid)
                order.append(i)
        print(f"[{part}] {len(flat)} windows -> computing distances to 55 galleries...")
        mat = precompute_all_permanent_distances(
            permanent_templates_dict=templates, all_val_windows=flat,
            window_radius=30, norm_mode="sum_lengths", n_workers=n_workers)
        out[f"{part}_D"] = np.stack([mat[p] for p in cohort_pids], axis=1)  # (n_win, 55)
        out[f"{part}_owner"] = np.array(owner)
        out[f"{part}_time"] = np.array(order, dtype=float)

    np.savez(ensure_parent(out_path), **out)
    print(f"Saved {out_path} in {time.time() - t0:.0f}s "
          f"(val {out['val_D'].shape}, test {out['test_D'].shape})")


if __name__ == "__main__":   # required on Windows for ProcessPoolExecutor
    main()
