"""
tnorm_fusion.py
===============
Cohort (T-norm) normalisation + Z-norm + block averaging, evaluated honestly.

T-norm idea: judge the claimed gallery's distance d_i against how the SAME
window scores against a cohort of other galleries:
        t_i = (d_i - mean(cohort)) / std(cohort)
A window that is hard for everybody (odd stride, pocket shift) gets a high d_i
but also a high cohort mean, so the difficulty cancels out.

HONEST-CASE RULE (important)
  Every impostor in this dataset is also an enrolled user, so their own gallery
  would sit in the cohort with a very low distance and make the claimed gallery
  look worse than it should. A real attacker is usually NOT enrolled, so that
  would inflate results. By default the cohort therefore EXCLUDES the window
  owner (for impostor trials) as well as the claimed gallery.
  --leaky switches this off, only to show how much it would inflate results.

Modes: none | z | t | zt | t_top<N>   (e.g. --topn 10 adds t_top10)
Z-norm parameters are fitted on VALIDATION windows only.
Selection rule: within each k, the mode with the best VALIDATION EER is
reported as the choice; test numbers are never used to choose.

Usage:  python tnorm_fusion.py --scores results/scores/scores.npz
        python tnorm_fusion.py --demo
"""
import argparse
import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent

from multi_window_fusion import run
from normalized_fusion import fit_gallery_stats, apply_norm


def tnorm(D, owner, gallery_ids, topn=None, leaky=False):
    N, G = D.shape
    col = {g: j for j, g in enumerate(gallery_ids)}
    oc = np.array([col[o] for o in owner])
    rows = np.arange(N)
    not_own = np.ones((N, G), bool)          # True where claimed gallery != owner
    not_own[rows, oc] = False

    if topn is None:
        # vectorised mean/std over all galleries except claimed (and owner unless leaky)
        S, Q = D.sum(1, keepdims=True), (D ** 2).sum(1, keepdims=True)
        d_own = D[rows, oc][:, None]
        if leaky:
            cnt = np.full((N, G), G - 1.0)
            s = S - D
            q = Q - D ** 2
        else:
            m = not_own.astype(float)
            cnt = G - 1.0 - m
            s = S - D - d_own * m
            q = Q - D ** 2 - (d_own ** 2) * m
        mu = s / cnt
        var = np.maximum(q / cnt - mu ** 2, 1e-12)
        return (D - mu) / np.sqrt(var)

    # top-N: cohort = the N closest galleries after removing claimed (and owner)
    out = np.empty_like(D)
    for i in range(G):
        tmp = D.copy()
        tmp[:, i] = np.inf
        if not leaky:
            msk = oc != i
            tmp[rows[msk], oc[msk]] = np.inf
        near = np.partition(tmp, topn - 1, axis=1)[:, :topn]
        out[:, i] = (D[:, i] - near.mean(1)) / np.maximum(near.std(1), 1e-9)
    return out


def make_demo(seed=1, n_people=14, n_win=120):
    """Synthetic data with a per-window 'difficulty' shared by all galleries."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n_people)
    bias = rng.normal(0, 0.02, n_people)
    out = {"gallery_ids": ids}
    for part in ("val", "test"):
        owner = np.repeat(ids, n_win)
        time = np.tile(np.arange(n_win), n_people).astype(float)
        diff = rng.normal(0, 0.035, len(owner))[:, None]       # window-level shift
        D = 0.152 + bias[None, :] + diff + rng.normal(0, 0.015, (len(owner), n_people))
        for r, o in enumerate(owner):
            D[r, o] = 0.125 + bias[o] + diff[r, 0] + rng.normal(0, 0.015)
        out.update({f"{part}_D": D, f"{part}_owner": owner, f"{part}_time": time})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=str, default=str(SCORES_DIR / "scores.npz"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--leaky", action="store_true", help="include owner in cohort (inflated, for comparison only)")
    ap.add_argument("--topn", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--window-sec", type=float, default=4.0)
    ap.add_argument("--step-sec", type=float, default=2.0)
    ap.add_argument("--out", type=str, default=str(ANALYSIS_DIR / "tnorm_fusion_results.csv"))
    a = ap.parse_args()

    data = make_demo() if a.demo else dict(np.load(a.scores, allow_pickle=True))
    gid = data["gallery_ids"]
    mu, sd = fit_gallery_stats(data["val_D"], data["val_owner"], gid)

    def build(mode):
        out = {}
        for p in ("val", "test"):
            D, ow = data[f"{p}_D"], data[f"{p}_owner"]
            if mode == "none":
                out[p] = D
            elif mode == "z":
                out[p] = apply_norm(D, mu, sd, "z")
            elif mode == "t":
                out[p] = tnorm(D, ow, gid, None, a.leaky)
            elif mode == "zt":
                out[p] = tnorm(apply_norm(D, mu, sd, "z"), ow, gid, None, a.leaky)
            else:  # t_top<N>
                out[p] = tnorm(D, ow, gid, a.topn, a.leaky)
        return out

    modes = ["none", "z", "t", "zt", f"t_top{a.topn}"]
    frames = []
    for mode in modes:
        nd = build(mode)
        d = dict(data)
        d["val_D"], d["test_D"] = nd["val"], nd["test"]
        df = run(d, a.ks, a.stride, a.window_sec, a.step_sec)
        df.insert(0, "norm", mode)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    cols = ["norm", "k", "seconds_of_walking", "val_EER_pct", "test_FAR_pct",
            "test_FRR_pct", "test_balanced_acc_pct", "test_diag_EER_pct"]
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(f"Cohort excludes window owner: {not a.leaky}\n")
    print(res[cols].to_string(index=False))

    print("\nChosen by VALIDATION EER within each k (test numbers never used to choose):")
    best = res.loc[res.groupby("k")["val_EER_pct"].idxmin()]
    print(best[cols].to_string(index=False))
    res.to_csv(ensure_parent(a.out), index=False)
    print(f"\nSaved: {a.out}")
