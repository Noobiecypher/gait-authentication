"""
curve_combined.py -- learning curve with Session 1 templates KEPT

session2_learning_curve.py used the fresh templates ALONE. With only 1 to 2 of
them that throws away the 8 Session 1 templates, which is why n=1 looked worse
than the baseline. Here each score is min(Session-1 min, fresh-template min).
No DTW is run; it reuses scores.npz and scores_curve.npz.

Usage (project root):  python curve_combined.py
"""
import argparse
import os
import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent
from multi_window_fusion import run
from session2_learning_curve import SPREAD_SUBSETS


def load_aligned(scores_path, curve_path):
    b = dict(np.load(scores_path, allow_pickle=True))
    c = dict(np.load(curve_path, allow_pickle=True))
    ow, tm = b["val_owner"], b["val_time"]
    n_by = {o: int((ow == o).sum()) for o in np.unique(ow)}
    mask = np.array([t >= n_by[o] // 2 + 1 for o, t in zip(ow, tm)])   # val_b rows
    assert mask.sum() == c["val_b_T"].shape[0], "val_b size mismatch"
    assert np.array_equal(ow[mask], c["val_b_owner"]), "val_b order mismatch"
    assert np.array_equal(b["test_owner"], c["test_owner"]), "test order mismatch"
    assert np.array_equal(b["gallery_ids"], c["gallery_ids"])
    return b["val_D"][mask], b["test_D"], c


def main(scores_path, curve_path, ks, stride):
    s1v, s1t, c = load_aligned(scores_path, curve_path)
    frames = []
    for mode in ("contiguous", "spread"):
        for n in (1, 2, 4, 8):
            sel = list(range(8, 8 + n)) if mode == "contiguous" else SPREAD_SUBSETS[n]
            dv = np.minimum(s1v, c["val_b_T"][:, :, sel].min(axis=2))
            dt = np.minimum(s1t, c["test_T"][:, :, sel].min(axis=2))
            data = {"gallery_ids": c["gallery_ids"], "val_D": dv, "val_owner": c["val_b_owner"],
                    "val_time": c["val_b_time"], "test_D": dt, "test_owner": c["test_owner"],
                    "test_time": c["test_time"]}
            df = run(data, ks, stride)
            df.insert(0, "templates", f"{mode} n={n}")
            frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    res = res.rename(columns={"test_balanced_acc_pct": "S1+S2_bal_acc"})
    learning_curve_results = ANALYSIS_DIR / "session2_learning_curve_results.csv"
    if learning_curve_results.exists():
        prev = pd.read_csv(learning_curve_results)[
            ["templates", "k", "test_balanced_acc_pct"]].rename(
            columns={"test_balanced_acc_pct": "S2-only_bal_acc"})
        res = res.merge(prev, on=["templates", "k"], how="left")
    cols = [c for c in ["templates", "k", "val_EER_pct", "test_FAR_pct", "test_FRR_pct",
                        "S1+S2_bal_acc", "S2-only_bal_acc", "test_diag_EER_pct"] if c in res]
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(res[cols].to_string(index=False))
    res.to_csv(ensure_parent(ANALYSIS_DIR / "curve_combined_results.csv"), index=False)
    print("\nReference: Session-1-only baseline 71.86% (k=1), 73.55% (k=5).")
    print("Saved: curve_combined_results.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(SCORES_DIR / "scores.npz"))
    ap.add_argument("--curve", default=str(SCORES_DIR / "scores_curve.npz"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    a = ap.parse_args()
    main(a.scores, a.curve, a.ks, a.stride)
