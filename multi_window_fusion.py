"""
multi_window_fusion.py
======================
Does averaging the DTW distance over k consecutive windows lower the EER?

Input: an .npz file with precomputed DTW distances (no DTW is re-run here).
For each partition (val, test):
    {part}_D      float array (n_windows, n_galleries)
                  distance of every window to every enrolled gallery
    {part}_owner  array (n_windows,)  participant ID who produced the window
    {part}_time   array (n_windows,)  window start time (for chronological order)
plus:
    gallery_ids   array (n_galleries,) participant ID for each column of D

Protocol (no leakage):
  1. Windows of each walker are sorted by time, thinned by `stride`
     (stride=2 removes the 50% overlap so blocks use independent data),
     then cut into non-overlapping blocks of k windows.
  2. A block's score against gallery i is the mean of its k distances.
     Genuine block: walker == gallery i.  Impostor block: walker != gallery i.
  3. The threshold is chosen at the EER on VALIDATION blocks only.
  4. That frozen threshold is applied to TEST blocks.

Usage:
    python multi_window_fusion.py --scores results/scores/scores.npz
    python multi_window_fusion.py --demo          # synthetic self-test
"""
import argparse
import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent


def eer_threshold(gen, imp):
    """Threshold where FAR ~= FRR (accept if distance <= threshold)."""
    gs, is_ = np.sort(gen), np.sort(imp)
    cand = np.unique(np.concatenate([gs, is_]))
    frr = 1.0 - np.searchsorted(gs, cand, side="right") / len(gs)
    far = np.searchsorted(is_, cand, side="right") / len(is_)
    i = int(np.argmin(np.abs(far - frr)))
    return float(cand[i]), float(far[i]), float(frr[i])


def far_frr_at(gen, imp, thr):
    return float(np.mean(imp <= thr)), float(np.mean(gen > thr))


def make_blocks(D, owner, time, gallery_ids, k, stride):
    col = {g: j for j, g in enumerate(gallery_ids)}
    gen, imp = [], []
    for o in np.unique(owner):
        if o not in col:
            continue
        idx = np.where(owner == o)[0]
        idx = idx[np.argsort(time[idx])][::stride]
        n = len(idx) // k
        if n == 0:
            continue
        blocks = D[idx[: n * k]].reshape(n, k, -1).mean(axis=1)  # (n, n_gal)
        own = blocks[:, col[o]]
        mask = np.ones(blocks.shape[1], bool)
        mask[col[o]] = False
        gen.append(own)
        imp.append(blocks[:, mask].ravel())
    return np.concatenate(gen), np.concatenate(imp)


def run(data, ks, stride, window_sec=4.0, step_sec=2.0):
    rows = []
    for k in ks:
        vg, vi = make_blocks(data["val_D"], data["val_owner"], data["val_time"],
                             data["gallery_ids"], k, stride)
        tg, ti = make_blocks(data["test_D"], data["test_owner"], data["test_time"],
                             data["gallery_ids"], k, stride)
        thr, vfar, vfrr = eer_threshold(vg, vi)
        tfar, tfrr = far_frr_at(tg, ti, thr)
        _, dfar, dfrr = eer_threshold(tg, ti)
        rows.append(dict(
            k=k, seconds_of_walking=(k - 1) * stride * step_sec + window_sec,
            val_EER_pct=100 * (vfar + vfrr) / 2,
            test_FAR_pct=100 * tfar, test_FRR_pct=100 * tfrr,
            test_balanced_acc_pct=100 * (1 - (tfar + tfrr) / 2),
            test_diag_EER_pct=100 * (dfar + dfrr) / 2,
            n_test_genuine=len(tg), n_test_impostor=len(ti)))
    return pd.DataFrame(rows)


def make_demo(seed=0, n_people=12, n_win=120):
    """Synthetic data shaped like your baseline: genuine ~0.119, impostor ~0.152."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n_people)
    out = {"gallery_ids": ids}
    for part in ("val", "test"):
        owner = np.repeat(ids, n_win)
        time = np.tile(np.arange(n_win), n_people).astype(float)
        D = rng.normal(0.152, 0.030, (len(owner), n_people))
        for r, o in enumerate(owner):
            D[r, o] = rng.normal(0.119, 0.034)
        out.update({f"{part}_D": D, f"{part}_owner": owner, f"{part}_time": time})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=str, default=str(SCORES_DIR / "scores.npz"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--window-sec", type=float, default=4.0)
    ap.add_argument("--step-sec", type=float, default=2.0)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 8, 10])
    ap.add_argument("--out", type=str, default=str(ANALYSIS_DIR / "multi_window_fusion_results.csv"))
    a = ap.parse_args()

    data = make_demo() if a.demo else dict(np.load(a.scores, allow_pickle=True))
    df = run(data, a.ks, a.stride, a.window_sec, a.step_sec)
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(df.to_string(index=False))
    df.to_csv(ensure_parent(a.out), index=False)
    print(f"\nSaved: {a.out}")
