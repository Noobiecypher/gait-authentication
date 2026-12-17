"""
dump_scores_v2.py -- save PER-TEMPLATE DTW distances (16 templates per person)

Same cohort, windows (4 s, 50% overlap), znorm_magnitude features and DTW
settings as dump_scores.py, but instead of keeping only the minimum over 8
templates it keeps all 16 stratified Session-1 template distances.
That lets template_aggregation.py test, offline and cheaply, other ways of
turning many template distances into one score (and 8 vs 16 templates).

Run from the project root:   python dump_scores_v2.py      (about 20-25 min)
Output: results/scores/scores_v2.npz (val_T, test_T: windows x 55 x 16)
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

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
from src.dtw_authentication import multivariate_dtw_distance

N_TEMPLATES = 16


def _worker(args):
    pid, templates, window_data, radius = args
    out = np.zeros((len(window_data), len(templates)), dtype=np.float32)
    for j, w in enumerate(window_data):
        for m, t in enumerate(templates):
            out[j, m] = multivariate_dtw_distance(w, t, window_radius=radius,
                                                  norm_mode="sum_lengths")
    return pid, out


def all_template_distances(templates, windows, radius=30, n_workers=8):
    data = [w.data for w in windows]
    pids = sorted(templates)
    tasks = [(p, templates[p], data, radius) for p in pids]
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for pid, arr in ex.map(_worker, tasks):
            res[pid] = arr
    print(f"  done in {time.time() - t0:.0f}s")
    return np.stack([res[p] for p in pids], axis=1)      # (n_win, n_gal, n_templ)


def main(n_workers=8, out_path=str(SCORES_DIR / "scores_v2.npz")):
    t0 = time.time()
    manifest = load_manifest()
    rp = manifest[manifest["placement"] == "RP"]
    s1 = set(rp[rp["session_int"] == 1]["participant_id"])
    s2 = set(rp[rp["session_int"] == 2]["participant_id"])
    cohort = sorted(s1 & s2)
    assert len(cohort) == 55, len(cohort)

    exp_dir = get_expanded_processed_data_dir()
    files = os.listdir(exp_dir)
    raw = []
    for p in cohort:
        for s in (1, 2):
            for sf in sorted(f for f in files if f.startswith(f"sub{p}-rp-s{s}_")):
                df = pd.read_csv(os.path.join(exp_dir, sf))
                raw.extend(extract_windows_from_segment(df, window_size=400, step_size=200))
    windows = transform_window_features(raw, feature_mode="znorm_magnitude")
    enrol, val, test = partition_enrol_val_test(windows, val_ratio=0.50)

    templates = {}
    for p in cohort:
        w = enrol[p]
        idx = np.linspace(0, len(w) - 1, N_TEMPLATES).astype(int)   # stratified over Session 1
        templates[p] = [w[i].data for i in idx]

    out = {"gallery_ids": np.array(cohort)}
    for part, wd in (("val", val), ("test", test)):
        flat, owner, order = [], [], []
        for p in cohort:
            for i, w in enumerate(wd[p]):
                flat.append(w); owner.append(p); order.append(i)
        print(f"[{part}] {len(flat)} windows x 55 galleries x {N_TEMPLATES} templates")
        out[f"{part}_T"] = all_template_distances(templates, flat, 30, n_workers)
        out[f"{part}_owner"] = np.array(owner)
        out[f"{part}_time"] = np.array(order, dtype=float)
    np.savez(ensure_parent(out_path), **out)
    print(f"Saved {out_path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
