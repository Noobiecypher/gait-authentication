"""
session2_learning_curve.py -- how little fresh Session 2 data is enough?

The oracle test gave each person 8 templates from the first half of Session 2
and balanced accuracy rose from about 72% to about 88%. This script asks how
that gain depends on the NUMBER of fresh templates and on HOW they are chosen.

Template sources (all from val_a = first half of the validation windows):
  contiguous : the first n windows in a row  (a short re-enrolment walk; this is
               the realistic "walk for a few seconds to re-enrol" story)
  spread     : n windows spread evenly across val_a (easier; templates cover
               more of the session)
Walking time of a contiguous set: (n - 1) * 2 s + 4 s  (4 s windows, 2 s step).

Split (same as session2_oracle.py, no overlap between parts):
  val_a -> templates,  1 boundary window dropped,  val_b -> threshold,  test -> result.

PROTOCOL NOTE: uses labelled Session 2 data; report as "with short re-enrolment".

Run from the project root in the x64 env (about 10-12 min of DTW).
Scores are saved to results/scores/ and tables to results/score_analysis/:
    python session2_learning_curve.py
    python session2_learning_curve.py --analyze-only
    python session2_learning_curve.py --demo
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from multi_window_fusion import run

SPREAD_SUBSETS = {1: [3], 2: [1, 5], 4: [0, 2, 5, 7], 8: list(range(8))}


def _worker(args):
    pid, templates, window_data, radius, fn = args
    out = np.zeros((len(window_data), len(templates)), dtype=np.float32)
    for j, w in enumerate(window_data):
        for m, t in enumerate(templates):
            out[j, m] = fn(w, t, window_radius=radius, norm_mode="sum_lengths")
    return pid, out


def all_dists(templates, windows, radius=30, n_workers=8):
    from src.dtw_authentication import multivariate_dtw_distance
    data = [w.data for w in windows]
    pids = sorted(templates)
    tasks = [(p, templates[p], data, radius, multivariate_dtw_distance) for p in pids]
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for pid, arr in ex.map(_worker, tasks):
            res[pid] = arr
    print(f"  done in {time.time() - t0:.0f}s")
    return np.stack([res[p] for p in pids], axis=1)        # (windows, 55, 16)


def dump(out_path=str(SCORES_DIR / "scores_curve.npz"), n_workers=8):
    from src.data_loader import load_manifest
    from src.preprocessing import get_expanded_processed_data_dir
    from src.segmentation import extract_windows_from_segment
    from src.experiments import transform_window_features, partition_enrol_val_test

    manifest = load_manifest()
    rp = manifest[manifest["placement"] == "RP"]
    cohort = sorted(set(rp[rp["session_int"] == 1]["participant_id"]) &
                    set(rp[rp["session_int"] == 2]["participant_id"]))
    assert len(cohort) == 55
    exp_dir = get_expanded_processed_data_dir()
    files = os.listdir(exp_dir)
    raw = []
    for p in cohort:
        for s in (1, 2):
            for sf in sorted(f for f in files if f.startswith(f"sub{p}-rp-s{s}_")):
                raw.extend(extract_windows_from_segment(
                    pd.read_csv(os.path.join(exp_dir, sf)), window_size=400, step_size=200))
    windows = transform_window_features(raw, feature_mode="znorm_magnitude")
    _, val, test = partition_enrol_val_test(windows, val_ratio=0.50)

    templates, vb, vb_o, vb_t, te, te_o, te_t = {}, [], [], [], [], [], []
    for p in cohort:
        v = val[p]
        half = len(v) // 2
        src = v[:half]
        spread = [src[i].data for i in np.linspace(0, half - 1, 8).astype(int)]
        contig = [src[i].data for i in range(8)]
        templates[p] = spread + contig                      # [0:8] spread, [8:16] contiguous
        for i, w in enumerate(v[half + 1:]):
            vb.append(w); vb_o.append(p); vb_t.append(i)
        for i, w in enumerate(test[p]):
            te.append(w); te_o.append(p); te_t.append(i)
    print(f"[val_b] {len(vb)} windows, [test] {len(te)} windows, 16 templates per person")
    np.savez(ensure_parent(out_path), gallery_ids=np.array(cohort),
             val_b_T=all_dists(templates, vb, 30, n_workers),
             val_b_owner=np.array(vb_o), val_b_time=np.array(vb_t, float),
             test_T=all_dists(templates, te, 30, n_workers),
             test_owner=np.array(te_o), test_time=np.array(te_t, float))
    print(f"Saved {out_path}")


def analyze(path, ks, stride):
    d = dict(np.load(path, allow_pickle=True))
    frames = []
    for mode in ("contiguous", "spread"):
        for n in (1, 2, 4, 8):
            sel = (list(range(8, 8 + n)) if mode == "contiguous"
                   else [8 * 0 + i for i in SPREAD_SUBSETS[n]])
            data = {"gallery_ids": d["gallery_ids"],
                    "val_D": d["val_b_T"][:, :, sel].min(axis=2),
                    "val_owner": d["val_b_owner"], "val_time": d["val_b_time"],
                    "test_D": d["test_T"][:, :, sel].min(axis=2),
                    "test_owner": d["test_owner"], "test_time": d["test_time"]}
            df = run(data, ks, stride)
            df.insert(0, "templates", f"{mode} n={n}")
            df.insert(1, "enrol_walk_sec", (n - 1) * 2 + 4 if mode == "contiguous" else np.nan)
            frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    cols = ["templates", "enrol_walk_sec", "k", "seconds_of_walking", "val_EER_pct",
            "test_FAR_pct", "test_FRR_pct", "test_balanced_acc_pct", "test_diag_EER_pct"]
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(res[cols].to_string(index=False))
    res.to_csv(ensure_parent(ANALYSIS_DIR / "session2_learning_curve_results.csv"), index=False)
    print("\nReference: Session-1-only baseline on the same windows was 71.86% (k=1), 73.55% (k=5).")
    print("Saved: session2_learning_curve_results.csv")


def demo():
    rng = np.random.default_rng(11)
    n, nw = 8, 60
    ids = np.arange(n)
    ow = np.repeat(ids, nw)
    tm = np.tile(np.arange(nw), n).astype(float)

    def mk():
        T = rng.normal(0.16, 0.03, (len(ow), n, 16))
        for r, o in enumerate(ow):
            T[r, o, :] = rng.normal(0.11, 0.03, 16)
        return T
    np.savez("/tmp/_c.npz", gallery_ids=ids, val_b_T=mk(), val_b_owner=ow, val_b_time=tm,
             test_T=mk(), test_owner=ow, test_time=tm)
    analyze("/tmp/_c.npz", [1], 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--file", default=str(SCORES_DIR / "scores_curve.npz"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        if not a.analyze_only:
            dump(a.file)
        analyze(a.file, a.ks, a.stride)
