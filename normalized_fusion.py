"""
normalized_fusion.py
====================
Per-gallery score normalisation (+ optional block averaging).

Problem: one global threshold is unfair because some galleries naturally give
higher distances than others. Fix: re-express each gallery's distances relative
to how strangers score against THAT gallery, then use one global threshold on
the re-expressed scores.

Modes
  none : raw distances (same as multi_window_fusion.py)
  mean : d - mu_i                (shift each gallery by its typical stranger distance)
  z    : (d - mu_i) / sigma_i    (shift and rescale; classic "Z-norm")
mu_i, sigma_i come from VALIDATION windows of other people scored against
gallery i. Test windows are never used to fit anything.

Usage:
    python normalized_fusion.py --scores results/scores/scores.npz
    python normalized_fusion.py --demo
"""
import argparse
import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent

from multi_window_fusion import run


def fit_gallery_stats(val_D, val_owner, gallery_ids):
    mu = np.zeros(len(gallery_ids))
    sd = np.ones(len(gallery_ids))
    for j, g in enumerate(gallery_ids):
        imp = val_D[val_owner != g, j]
        mu[j], sd[j] = imp.mean(), imp.std()
    return mu, sd


def apply_norm(D, mu, sd, mode):
    if mode == "none":
        return D
    if mode == "mean":
        return D - mu[None, :]
    if mode == "z":
        return (D - mu[None, :]) / sd[None, :]
    raise ValueError(mode)


def make_demo(seed=0, n_people=12, n_win=120):
    """Synthetic data where galleries differ in how 'strict' they are."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n_people)
    bias = rng.normal(0.0, 0.03, n_people)        # per-gallery offset
    scale = rng.uniform(0.7, 1.4, n_people)       # per-gallery spread
    out = {"gallery_ids": ids}
    for part in ("val", "test"):
        owner = np.repeat(ids, n_win)
        time = np.tile(np.arange(n_win), n_people).astype(float)
        D = (0.152 + bias[None, :]) + scale[None, :] * rng.normal(0, 0.030, (len(owner), n_people))
        for r, o in enumerate(owner):
            D[r, o] = (0.119 + bias[o]) + scale[o] * rng.normal(0, 0.034)
        out.update({f"{part}_D": D, f"{part}_owner": owner, f"{part}_time": time})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=str, default=str(SCORES_DIR / "scores.npz"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--window-sec", type=float, default=4.0)
    ap.add_argument("--step-sec", type=float, default=2.0)
    ap.add_argument("--out", type=str, default=str(ANALYSIS_DIR / "normalized_fusion_results.csv"))
    a = ap.parse_args()

    data = make_demo() if a.demo else dict(np.load(a.scores, allow_pickle=True))
    mu, sd = fit_gallery_stats(data["val_D"], data["val_owner"], data["gallery_ids"])
    print(f"Per-gallery stranger-distance mean: min {mu.min():.4f}, max {mu.max():.4f}")
    print(f"Per-gallery stranger-distance std : min {sd.min():.4f}, max {sd.max():.4f}\n")

    frames = []
    for mode in ("none", "mean", "z"):
        d = dict(data)
        d["val_D"] = apply_norm(data["val_D"], mu, sd, mode)
        d["test_D"] = apply_norm(data["test_D"], mu, sd, mode)
        df = run(d, a.ks, a.stride, a.window_sec, a.step_sec)
        df.insert(0, "norm", mode)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    cols = ["norm", "k", "seconds_of_walking", "val_EER_pct", "test_FAR_pct",
            "test_FRR_pct", "test_balanced_acc_pct", "test_diag_EER_pct"]
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(res[cols].to_string(index=False))
    res.to_csv(ensure_parent(a.out), index=False)
    print(f"\nSaved: {a.out}")
