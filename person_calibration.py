"""
person_calibration.py -- one global threshold vs a threshold per person

The diagnostic showed typical people are separable (median d' about 1.95), but
a single global threshold treats a 'lenient' gallery and a 'drifted' person the
same. Here every gallery i gets its own threshold, chosen on VALIDATION windows
(Session 2, first half: this person's own windows vs strangers' windows) and
then applied to the held-out TEST windows.

PROTOCOL NOTE (state this when you report it): this needs a short labelled
calibration period from the same session as the test data. It is NOT the pure
"enrol on Session 1 only" protocol, so report it as a separate result.

Small-sample safety: with few genuine blocks the per-person estimate is noisy,
so it is shrunk toward the global threshold:
      thr_i = w * thr_i_est + (1 - w) * thr_global,   w = n_i / (n_i + n0)

Usage: python person_calibration.py --scores results/scores/scores.npz [--n0 20]
       python person_calibration.py --demo
"""
import argparse
import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent

from multi_window_fusion import eer_threshold


def blocks(D, owner, time, gid, k, stride):
    col = {g: j for j, g in enumerate(gid)}
    gv, gc, iv, ic = [], [], [], []
    for o in np.unique(owner):
        idx = np.where(owner == o)[0]
        idx = idx[np.argsort(time[idx])][::stride]
        n = len(idx) // k
        if n == 0:
            continue
        b = D[idx[: n * k]].reshape(n, k, -1).mean(axis=1)
        j = col[o]
        gv.append(b[:, j]); gc.append(np.full(n, j))
        keep = np.arange(b.shape[1]) != j
        iv.append(b[:, keep].ravel())
        ic.append(np.tile(np.arange(b.shape[1])[keep], n))
    return (np.concatenate(gv), np.concatenate(gc),
            np.concatenate(iv), np.concatenate(ic))


def per_person_thresholds(vg, vgc, vi, vic, thr_global, n0, n_gal):
    thr = np.full(n_gal, thr_global)
    for j in range(n_gal):
        g, i = vg[vgc == j], vi[vic == j]
        if len(g) < 3 or len(i) < 3:
            continue
        t, _, _ = eer_threshold(g, i)
        w = len(g) / (len(g) + n0)
        thr[j] = w * t + (1 - w) * thr_global
    return thr


def evaluate(gv, gc, iv, ic, thr):
    frr = np.mean(gv > thr[gc])
    far = np.mean(iv <= thr[ic])
    macro_frr = np.mean([np.mean(gv[gc == j] > thr[j]) for j in np.unique(gc)])
    macro_far = np.mean([np.mean(iv[ic == j] <= thr[j]) for j in np.unique(ic)])
    return far, frr, macro_far, macro_frr


def make_demo(seed=5, n=15, nw=100):
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    own_mu = rng.uniform(0.08, 0.19, n)       # people differ a lot
    st_mu = rng.uniform(0.13, 0.18, n)
    out = {"gallery_ids": ids}
    for p in ("val", "test"):
        owner = np.repeat(ids, nw)
        D = rng.normal(0, 0.03, (len(owner), n)) + st_mu[None, :]
        for r, o in enumerate(owner):
            D[r, o] = rng.normal(own_mu[o], 0.03)
        out.update({f"{p}_D": D, f"{p}_owner": owner,
                    f"{p}_time": np.tile(np.arange(nw), n).astype(float)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=str, default=str(SCORES_DIR / "scores.npz"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--n0", type=float, default=20.0)
    ap.add_argument("--out", type=str, default=str(ANALYSIS_DIR / "person_calibration_results.csv"))
    a = ap.parse_args()

    data = make_demo() if a.demo else dict(np.load(a.scores, allow_pickle=True))
    gid = data["gallery_ids"]
    rows = []
    for k in a.ks:
        vg, vgc, vi, vic = blocks(data["val_D"], data["val_owner"], data["val_time"], gid, k, a.stride)
        tg, tgc, ti, tic = blocks(data["test_D"], data["test_owner"], data["test_time"], gid, k, a.stride)
        tg_glob, _, _ = eer_threshold(vg, vi)
        for name, thr in (("global", np.full(len(gid), tg_glob)),
                          ("per-person", per_person_thresholds(vg, vgc, vi, vic, tg_glob, a.n0, len(gid)))):
            far, frr, mfar, mfrr = evaluate(tg, tgc, ti, tic, thr)
            rows.append(dict(k=k, threshold=name, test_FAR_pct=100 * far, test_FRR_pct=100 * frr,
                             test_balanced_acc_pct=100 * (1 - (far + frr) / 2),
                             macro_balanced_acc_pct=100 * (1 - (mfar + mfrr) / 2)))
    res = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(res.to_string(index=False))
    res.to_csv(ensure_parent(a.out), index=False)
    print(f"\nSaved: {a.out}")
