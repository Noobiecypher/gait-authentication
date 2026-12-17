"""
participant_diagnostic.py
=========================
Who is failing, and why?  Works on scores.npz only (no DTW is re-run).

For each enrolled person i (their gallery), at the frozen threshold:
  gen_accept   share of i's own windows accepted by gallery i        (1 - FRR_i)
  stranger_acc share of other people's windows accepted by gallery i (FAR_i)
  d_prime      separation between i's own distances and strangers'
               distances to gallery i (bigger = easier to tell apart)
Also reports rank-1 identification: is the true owner's gallery the closest
of all 55?  (chance is about 1.8%).

Usage: python participant_diagnostic.py --scores results/scores/scores.npz [--thr 0.1336]
"""
import argparse
import numpy as np
import pandas as pd

from artifact_paths import ANALYSIS_DIR, SCORES_DIR, ensure_parent


def per_person(D, owner, gid, thr):
    rows = []
    for j, g in enumerate(gid):
        own = D[owner == g, j]
        oth = D[owner != g, j]
        sd = np.sqrt((own.var() + oth.var()) / 2)
        rows.append(dict(
            pid=g, n_own=len(own),
            gen_accept_pct=100 * np.mean(own <= thr),
            stranger_acc_pct=100 * np.mean(oth <= thr),
            own_mean=own.mean(), stranger_mean=oth.mean(),
            d_prime=(oth.mean() - own.mean()) / sd))
    return pd.DataFrame(rows)


def identification(D, owner, gid):
    col = {g: j for j, g in enumerate(gid)}
    oc = np.array([col[o] for o in owner])
    rank = (D < D[np.arange(len(D)), oc][:, None]).sum(1)   # 0 = owner is closest
    return 100 * np.mean(rank == 0), 100 * np.mean(rank < 5), float(np.median(rank + 1))


def make_demo(seed=2, n=20, nw=100):
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    quality = rng.uniform(0.0, 0.08, n)          # some people drift a lot
    out = {"gallery_ids": ids}
    for p in ("val", "test"):
        owner = np.repeat(ids, nw)
        D = rng.normal(0.152, 0.03, (len(owner), n))
        for r, o in enumerate(owner):
            D[r, o] = rng.normal(0.10 + quality[o], 0.03)
        out.update({f"{p}_D": D, f"{p}_owner": owner})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=str, default=str(SCORES_DIR / "scores.npz"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--thr", type=float, default=0.13362185565710222)
    ap.add_argument("--out", type=str, default=str(ANALYSIS_DIR / "participant_diagnostic.csv"))
    a = ap.parse_args()

    data = make_demo() if a.demo else dict(np.load(a.scores, allow_pickle=True))
    gid = data["gallery_ids"]
    t = per_person(data["test_D"], data["test_owner"], gid, a.thr)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")

    r1, r5, med = identification(data["test_D"], data["test_owner"], gid)
    print(f"Test identification: rank-1 {r1:.1f}%, top-5 {r5:.1f}%, median rank {med:.0f} of {len(gid)}")
    print(f"d' across people: median {t.d_prime.median():.2f}, "
          f"min {t.d_prime.min():.2f}, max {t.d_prime.max():.2f}")
    print(f"People with d' < 0.5 (barely separable): {(t.d_prime < 0.5).sum()} of {len(t)}")
    print(f"People rejecting >50% of their own windows: {(t.gen_accept_pct < 50).sum()} of {len(t)}")
    print(f"People accepting >40% of strangers (leaky galleries): {(t.stranger_acc_pct > 40).sum()} of {len(t)}\n")

    print("10 hardest people (lowest d'):")
    print(t.sort_values("d_prime").head(10).to_string(index=False))
    print("\n10 easiest people:")
    print(t.sort_values("d_prime").tail(10).to_string(index=False))

    # how concentrated are the errors?
    fr = (100 - t.gen_accept_pct) * t.n_own / 100
    worst = fr.sort_values(ascending=False)
    share = 100 * worst.head(10).sum() / worst.sum()
    print(f"\nThe 10 worst people account for {share:.0f}% of all false rejections.")
    t.to_csv(ensure_parent(a.out), index=False)
    print(f"Saved: {a.out}")
