"""
session2_oracle.py -- how much of the error is session drift?

Decisive experiment. Give each person extra templates taken from the FIRST part
of Session 2 and see how much better the system gets on held-out Session 2.
  * Big jump  -> drift is the problem; re-enrolment / working adaptation is the fix.
  * Small jump -> the distance / representation is the limit; improve features.

Split of Session 2 per person (all chronological, no overlap between parts):
    val_a  = first half of the validation windows  -> source of 8 new templates
    (1 boundary window dropped, because neighbouring windows overlap 50%)
    val_b  = rest of validation                    -> threshold calibration
    test   = untouched held-out windows            -> reported result
Three systems are compared on the SAME val_b / test windows:
    S1-only   : 8 Session-1 templates (current baseline, from scores.npz)
    S2-only   : 8 templates from val_a
    S1+S2     : minimum over both sets

PROTOCOL NOTE: this uses LABELLED Session 2 data for templates. It is an upper
bound for what adaptation could reach, not a Session-1-only result.

Needs results/scores/scores.npz from dump_scores.py. Run from the project root (x64 env):
    python session2_oracle.py              # about 5-8 min of DTW, then the table
    python session2_oracle.py --analyze-only
    python session2_oracle.py --demo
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


def _worker(args):
    pid, templates, window_data, radius, fn = args
    out = np.zeros(len(window_data), dtype=np.float32)
    for j, w in enumerate(window_data):
        out[j] = min(fn(w, t, window_radius=radius, norm_mode="sum_lengths") for t in templates)
    return pid, out


def s2_distances(templates, windows, radius=30, n_workers=8):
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
    return np.stack([res[p] for p in pids], axis=1)


def dump(out_path=str(SCORES_DIR / "scores_oracle.npz"), n_workers=8):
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

    templates, val_b, test_flat = {}, [], []
    for p in cohort:
        v = val[p]
        half = len(v) // 2
        src = v[:half]
        idx = np.linspace(0, len(src) - 1, 8).astype(int)
        templates[p] = [src[i].data for i in idx]
        val_b.extend(v[half + 1:])
        test_flat.extend(test[p])
    print(f"[val_b] {len(val_b)} windows, [test] {len(test_flat)} windows vs 8 Session-2 templates")
    np.savez(ensure_parent(out_path), gallery_ids=np.array(cohort),
             val_b_S2=s2_distances(templates, val_b, 30, n_workers),
             test_S2=s2_distances(templates, test_flat, 30, n_workers))
    print(f"Saved {out_path}")


def analyze(scores_path, oracle_path, ks, stride):
    base = dict(np.load(scores_path, allow_pickle=True))
    orc = dict(np.load(oracle_path, allow_pickle=True))
    gid = base["gallery_ids"]
    ow, tm = base["val_owner"], base["val_time"]
    n_by = {o: int((ow == o).sum()) for o in np.unique(ow)}
    mask = np.array([t >= n_by[o] // 2 + 1 for o, t in zip(ow, tm)])      # = val_b rows
    assert mask.sum() == orc["val_b_S2"].shape[0], (mask.sum(), orc["val_b_S2"].shape)
    common = dict(gallery_ids=gid, val_owner=ow[mask], val_time=tm[mask],
                  test_owner=base["test_owner"], test_time=base["test_time"])
    s1v, s1t = base["val_D"][mask], base["test_D"]
    s2v, s2t = orc["val_b_S2"], orc["test_S2"]
    frames = []
    for name, (dv, dt) in {"S1-only": (s1v, s1t), "S2-only": (s2v, s2t),
                           "S1+S2 (min)": (np.minimum(s1v, s2v), np.minimum(s1t, s2t))}.items():
        df = run({**common, "val_D": dv, "test_D": dt}, ks, stride)
        df.insert(0, "templates", name)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    cols = ["templates", "k", "seconds_of_walking", "val_EER_pct", "test_FAR_pct",
            "test_FRR_pct", "test_balanced_acc_pct", "test_diag_EER_pct"]
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(res[cols].to_string(index=False))
    res.to_csv(ensure_parent(ANALYSIS_DIR / "session2_oracle_results.csv"), index=False)
    print("\nSaved: session2_oracle_results.csv")


def demo():
    rng = np.random.default_rng(7)
    n, nw = 10, 60
    ids = np.arange(n)
    ow = np.repeat(ids, nw)
    tm = np.tile(np.arange(nw), n).astype(float)
    mk = lambda mu_own: np.where(np.arange(n)[None, :] == ow[:, None],
                                 rng.normal(mu_own, 0.03, (len(ow), n)),
                                 rng.normal(0.15, 0.03, (len(ow), n)))
    base = dict(gallery_ids=ids, val_owner=ow, val_time=tm, test_owner=ow, test_time=tm,
                val_D=mk(0.15), test_D=mk(0.15))
    mask = np.array([t >= nw // 2 + 1 for t in tm])
    orc = dict(gallery_ids=ids, val_b_S2=mk(0.10)[mask], test_S2=mk(0.10))
    np.savez("/tmp/_b.npz", **base); np.savez("/tmp/_o.npz", **orc)
    analyze("/tmp/_b.npz", "/tmp/_o.npz", [1, 5], 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--scores", default=str(SCORES_DIR / "scores.npz"))
    ap.add_argument("--oracle", default=str(SCORES_DIR / "scores_oracle.npz"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        if not a.analyze_only:
            dump(a.oracle)
        analyze(a.scores, a.oracle, a.ks, a.stride)
