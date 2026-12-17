"""
template_aggregation.py -- how should many template distances become one score?

The baseline takes the MINIMUM over a person's templates. That rewards luck: a
stranger only has to resemble ONE template. Averaging the few nearest templates
needs several templates to agree, which should hurt strangers more than owners.

Needs results/scores/scores_v2.npz from dump_scores_v2.py (per-template distances).
Aggregations compared (all computed offline, no DTW re-run):
  min8        : min over every 2nd template  (about the current baseline)
  min16       : min over all 16
  mean2_of_8  : mean of the 2 smallest of the 8
  mean3_of_16 : mean of the 3 smallest of the 16
  mean4_of_16 : mean of the 4 smallest of the 16
  median8     : median of the 8
Each is tested raw and with per-gallery Z-norm (fitted on validation only),
at several block sizes k. Choice per k is by VALIDATION EER only.

Usage: python template_aggregation.py --scores results/scores/scores_v2.npz
       python template_aggregation.py --demo
"""
import argparse
import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent

from multi_window_fusion import run
from normalized_fusion import fit_gallery_stats, apply_norm


def aggregate(T, mode):
    if mode == "min8":
        return T[:, :, 0::2].min(axis=2)
    S16 = np.sort(T, axis=2)
    S8 = np.sort(T[:, :, 0::2], axis=2)
    if mode == "min16":
        return S16[:, :, 0]
    if mode == "mean2_of_8":
        return S8[:, :, :2].mean(axis=2)
    if mode == "mean3_of_16":
        return S16[:, :, :3].mean(axis=2)
    if mode == "mean4_of_16":
        return S16[:, :, :4].mean(axis=2)
    if mode == "median8":
        return np.median(T[:, :, 0::2], axis=2)
    raise ValueError(mode)


def make_demo(seed=3, n=10, nw=80, M=16):
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    out = {"gallery_ids": ids}
    for p in ("val", "test"):
        owner = np.repeat(ids, nw)
        T = rng.normal(0.17, 0.03, (len(owner), n, M))
        for r, o in enumerate(owner):
            T[r, o, :] = rng.normal(0.14, 0.03, M)
        out.update({f"{p}_T": T, f"{p}_owner": owner,
                    f"{p}_time": np.tile(np.arange(nw), n).astype(float)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=str, default=str(SCORES_DIR / "scores_v2.npz"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--out", type=str, default=str(ANALYSIS_DIR / "template_aggregation_results.csv"))
    a = ap.parse_args()

    data = make_demo() if a.demo else dict(np.load(a.scores, allow_pickle=True))
    gid = data["gallery_ids"]
    frames = []
    for mode in ["min8", "min16", "mean2_of_8", "mean3_of_16", "mean4_of_16", "median8"]:
        Dv, Dt = aggregate(data["val_T"], mode), aggregate(data["test_T"], mode)
        mu, sd = fit_gallery_stats(Dv, data["val_owner"], gid)
        for nm in ("none", "z"):
            d = {"gallery_ids": gid, "val_owner": data["val_owner"], "val_time": data["val_time"],
                 "test_owner": data["test_owner"], "test_time": data["test_time"],
                 "val_D": apply_norm(Dv, mu, sd, nm), "test_D": apply_norm(Dt, mu, sd, nm)}
            df = run(d, a.ks, a.stride)
            df.insert(0, "agg", f"{mode}/{nm}")
            frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    cols = ["agg", "k", "seconds_of_walking", "val_EER_pct", "test_FAR_pct",
            "test_FRR_pct", "test_balanced_acc_pct", "test_diag_EER_pct"]
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(res[cols].to_string(index=False))
    print("\nChosen by VALIDATION EER within each k:")
    best = res.loc[res.groupby("k")["val_EER_pct"].idxmin()]
    print(best[cols].to_string(index=False))
    res.to_csv(ensure_parent(a.out), index=False)
    print(f"\nSaved: {a.out}")
