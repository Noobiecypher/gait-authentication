"""
train_embedding.py -- learn a gait embedding (1D-CNN) to replace DTW as the distance
=====================================================================================
Idea: instead of a hand-written ruler (DTW), LEARN a mapping from a 4 s window to a
vector, so that windows from the same person are close (cosine) and windows from
different people are far. Then the rest of your pipeline (block fusion, Z-norm,
per-person thresholds, the oracle experiments) runs unchanged on the new distances.

NO LEAKAGE RULE
  The network is trained ONLY on participants that are NOT in the 55-person
  cross-session cohort (the RP participants who lack S1+S2). The 55 people are
  only used afterwards, exactly like dump_scores.py:
     enrolment : 8 stratified Session-1 windows  -> templates
     validation: Session 2, first 50%            -> threshold (frozen on val)
     test      : Session 2, second 50%           -> reported
  Model selection (best epoch) uses a held-out slice of the NON-cohort people,
  never the 55.

Training: normalised-softmax with a cosine margin (CosFace) over the training
identities. Augmentation targets the drift you found: random amplitude scaling
(swing intensity), random time-stretch (cadence), noise.

Output: results/scores/scores_cnn.npz with the same keys as scores.npz
   gallery_ids, val_D, val_owner, val_time, test_D, test_owner, test_time
where D = prototype distance (cosine distance to the mean template embedding).
Extra keys: val_D_min / test_D_min (min over the 8 template distances, the
analogue of your DTW baseline) and val_T / test_T (per-template, (N, 55, 8)).

Usage (project root, next to multi_window_fusion.py and src/):
    python train_embedding.py --demo                 # 1-2 min smoke test, synthetic
    python train_embedding.py                        # real run
    python train_embedding.py --no-aug               # ablation: no augmentation
    python train_embedding.py --epochs 60 --emb 128
Requires: torch  (pip install torch)
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from artifact_paths import EMBEDDING_RESULTS_DIR, SCORES_DIR, ensure_parent

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from multi_window_fusion import run, eer_threshold


# --------------------------------------------------------------------------- data
def _arr(w):
    """GaitWindow -> float32 array shaped (T, C)."""
    a = np.asarray(w.data, dtype=np.float32)
    return a[:, None] if a.ndim == 1 else a


def load_real(feature_mode="znorm_magnitude"):
    from src.data_loader import load_manifest
    from src.preprocessing import get_expanded_processed_data_dir
    from src.segmentation import extract_windows_from_segment
    from src.experiments import transform_window_features, partition_enrol_val_test

    manifest = load_manifest()
    rp = manifest[manifest["placement"] == "RP"]
    s1 = set(rp[rp["session_int"] == 1]["participant_id"])
    s2 = set(rp[rp["session_int"] == 2]["participant_id"])
    cohort = sorted(s1 & s2)
    if len(cohort) != 55:
        raise RuntimeError(f"Expected the established 55-person RP cohort, found {len(cohort)}.")
    others = sorted(set(rp["participant_id"]) - set(cohort))

    exp_dir = get_expanded_processed_data_dir()
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(
            f"Processed recordings not found at {exp_dir}. Run the project preprocessing pipeline first."
        )
    files = os.listdir(exp_dir)

    def raw_for(p, sessions=(1, 2)):
        out = []
        for s in sessions:
            for sf in sorted(f for f in files if f.startswith(f"sub{p}-rp-s{s}_")):
                df = pd.read_csv(os.path.join(exp_dir, sf))
                out.extend(extract_windows_from_segment(df, window_size=400, step_size=200))
        return out

    # ---- cohort: identical to dump_scores.py so the rows line up with scores.npz
    raw = []
    for p in cohort:
        raw.extend(raw_for(p))
    windows = transform_window_features(raw, feature_mode=feature_mode)
    enrol, val, test = partition_enrol_val_test(windows, val_ratio=0.50)

    templates = {}
    for p in cohort:
        s1w = enrol[p]
        if not s1w:
            raise RuntimeError(f"No Session-1 enrolment windows found for participant {p}.")
        sel = s1w if len(s1w) < 8 else [s1w[i] for i in np.linspace(0, len(s1w) - 1, 8, dtype=int)]
        templates[p] = np.stack([_arr(w) for w in sel])

    def flat(wd):
        arrs, owner, order = [], [], []
        for p in cohort:
            for i, w in enumerate(wd[p]):
                arrs.append(_arr(w)); owner.append(p); order.append(i)
        return np.stack(arrs), np.array(owner), np.array(order, float)

    # ---- training people (never in the cohort)
    train = {}
    for p in others:
        raw_p = raw_for(p)
        if not raw_p:
            continue
        tw = transform_window_features(raw_p, feature_mode=feature_mode)
        train[p] = np.stack([_arr(w) for w in tw])
    if len(train) < 5:
        raise RuntimeError(f"Only {len(train)} non-cohort identities have usable data; at least 5 are required.")
    if any(not len(val[p]) for p in cohort) or any(not len(test[p]) for p in cohort):
        raise RuntimeError("Every cross-session participant must have validation and test windows.")
    print(f"[data] cohort {len(cohort)} people | training pool {len(train)} people, "
          f"{sum(len(v) for v in train.values())} windows")
    return dict(train=train, cohort=cohort, templates=templates, val=flat(val), test=flat(test))


def load_demo(seed=0, T=400, n_train=24, n_cohort=10):
    """Synthetic 'gait': person-specific cadence + harmonic mix, session-2 drift."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / 100.0

    def person():
        return dict(f=rng.uniform(1.6, 2.4), a=rng.uniform(0.3, 1.0, 3), ph=rng.uniform(0, 6.28, 3))

    def gen(P, n, drift):
        out = []
        for _ in range(n):
            f = P["f"] * (1 + rng.normal(0, 0.02 + 0.03 * drift))
            amp = P["a"] * (1 + drift * rng.normal(0, 0.4, 3))
            x = sum(amp[h] * np.sin(2 * np.pi * f * (h + 1) * t + P["ph"][h]) for h in range(3))
            x = x + rng.normal(0, 0.3, T)
            out.append(((x - x.mean()) / (x.std() + 1e-8))[:, None].astype(np.float32))
        return np.stack(out)

    train = {1000 + i: gen(person(), 80, 0.0) for i in range(n_train)}
    cohort = list(range(n_cohort))
    P = {p: person() for p in cohort}
    templates = {p: gen(P[p], 8, 0.0) for p in cohort}

    def part(n):
        arrs, owner, order = [], [], []
        for p in cohort:
            a = gen(P[p], n, 1.0)
            arrs.append(a); owner += [p] * n; order += list(range(n))
        return np.concatenate(arrs), np.array(owner), np.array(order, float)

    return dict(train=train, cohort=cohort, templates=templates, val=part(40), test=part(40))


# --------------------------------------------------------------------------- model
class Embedder(nn.Module):
    def __init__(self, in_ch=1, emb=64, width=32, dropout=0.2):
        super().__init__()
        chans = [in_ch, width, width * 2, width * 4, width * 4]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv1d(a, b, 7, padding=3, bias=False), nn.BatchNorm1d(b), nn.ReLU(inplace=True),
                       nn.Conv1d(b, b, 7, padding=3, bias=False), nn.BatchNorm1d(b), nn.ReLU(inplace=True),
                       nn.MaxPool1d(2)]
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(chans[-1] * 2, emb)

    def forward(self, x):                      # x: (B, C, T)
        h = self.body(x)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)   # global avg + max pooling
        return self.fc(self.drop(h))


class CosFaceHead(nn.Module):
    """Normalised softmax with additive cosine margin: pushes people apart with a gap."""
    def __init__(self, emb, n_cls, s=20.0, m=0.2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_cls, emb) * 0.01)
        self.s, self.m = s, m

    def forward(self, e, y):
        cos = F.normalize(e, dim=1) @ F.normalize(self.W, dim=1).T
        return F.cross_entropy(self.s * (cos - self.m * F.one_hot(y, cos.size(1))), y)


def augment(x):
    """x: (B, C, T) tensor. Time-stretch, amplitude scale (swing intensity), noise."""
    B, C, T = x.shape
    out = torch.empty_like(x)
    r = torch.empty(B).uniform_(0.9, 1.1)
    for b in range(B):
        L = max(16, int(round(T * r[b].item())))
        xb = F.interpolate(x[b:b + 1], size=L, mode="linear", align_corners=False)
        if L >= T:
            st = np.random.randint(0, L - T + 1)
            xb = xb[..., st:st + T]
        else:
            xb = F.pad(xb, (0, T - L), mode="replicate")
        out[b] = xb[0]
    s = torch.empty(B, 1, 1).uniform_(0.7, 1.4)
    m = out.mean(dim=2, keepdim=True)
    out = (out - m) * s + m
    return out + 0.05 * torch.randn_like(out)


@torch.no_grad()
def embed(model, arrs, device, bs=512):
    model.eval()
    outs = []
    for i in range(0, len(arrs), bs):
        x = torch.from_numpy(arrs[i:i + bs]).permute(0, 2, 1).to(device)
        outs.append(F.normalize(model(x), dim=1).cpu())
    return torch.cat(outs).numpy()


def dev_eer(model, dev_arrs, dev_pid, dev_idx, device, rng):
    """EER on held-out NON-cohort people; skips overlapping neighbours of the same person."""
    E = embed(model, dev_arrs, device)
    D = 1.0 - E @ E.T
    same = dev_pid[:, None] == dev_pid[None, :]
    near = same & (np.abs(dev_idx[:, None] - dev_idx[None, :]) <= 1)
    iu = np.triu_indices(len(E), 1)
    d, sm, nr = D[iu], same[iu], near[iu]
    gen, imp = d[sm & ~nr], d[~sm]
    if not len(gen) or not len(imp):
        raise RuntimeError("The held-out development set needs genuine and impostor pairs.")
    if len(imp) > 300000:
        imp = rng.choice(imp, 300000, replace=False)
    _, far, frr = eer_threshold(gen, imp)
    return 100 * (far + frr) / 2


# --------------------------------------------------------------------------- main
def main(a):
    if a.epochs < 1 or a.batch < 2 or a.emb < 2 or a.width < 2:
        raise ValueError("--epochs, --emb, and --width must be positive; --batch must be at least 2.")
    if not 0 < a.dev_frac < 1:
        raise ValueError("--dev-frac must be between 0 and 1.")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    data = load_demo(a.seed) if a.demo else load_real(a.feature_mode)
    used_feature_mode = "synthetic_1d" if a.demo else a.feature_mode
    if a.demo:
        a.epochs = min(a.epochs, 15)
    print(f"[device] {device}")

    # split NON-cohort people into train / dev (dev picks the best epoch)
    ids = sorted(data["train"])
    rng.shuffle(ids)
    if len(ids) < 4:
        raise RuntimeError("At least four non-cohort identities are needed for an identity-disjoint train/dev split.")
    n_dev = max(2, int(round(a.dev_frac * len(ids))))
    n_dev = min(n_dev, len(ids) - 2)
    dev_ids, tr_ids = ids[:n_dev], ids[n_dev:]
    Xtr = np.concatenate([data["train"][p] for p in tr_ids])
    ytr = np.concatenate([np.full(len(data["train"][p]), k) for k, p in enumerate(tr_ids)])
    dev_arrs = np.concatenate([data["train"][p] for p in dev_ids])
    dev_pid = np.concatenate([np.full(len(data["train"][p]), p) for p in dev_ids])
    dev_idx = np.concatenate([np.arange(len(data["train"][p])) for p in dev_ids])
    print(f"[split] train {len(tr_ids)} people / {len(Xtr)} windows | dev {len(dev_ids)} people / {len(dev_arrs)} windows")

    in_ch = Xtr.shape[2]
    model = Embedder(in_ch, a.emb, a.width).to(device)
    head = CosFaceHead(a.emb, len(tr_ids)).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    steps = max(1, int(np.ceil(len(Xtr) / a.batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps)

    best, best_state = 1e9, None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); head.train()
        perm = np.random.permutation(len(Xtr))
        tot = 0.0
        for s in range(steps):
            idx = perm[s * a.batch:(s + 1) * a.batch]
            x = torch.from_numpy(Xtr[idx]).permute(0, 2, 1)
            if not a.no_aug:
                x = augment(x)
            x, y = x.to(device), torch.from_numpy(ytr[idx]).to(device)
            loss = head(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        eer = dev_eer(model, dev_arrs, dev_pid, dev_idx, device, rng)
        flag = ""
        if eer < best:
            best, best_state, flag = eer, copy.deepcopy(model.state_dict()), "  <- best"
        print(f"epoch {ep:3d}/{a.epochs} | loss {tot / steps:.3f} | dev EER {eer:5.2f}% | {time.time() - t0:.0f}s{flag}")
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    print(f"[model] best dev EER {best:.2f}% (non-cohort people, so no test leakage)")

    # ---- score the 55-person cohort with the frozen network
    cohort = data["cohort"]
    Tm = np.stack([embed(model, data["templates"][p], device) for p in cohort])    # (G, 8, E)
    flatT = Tm.reshape(-1, Tm.shape[2])
    proto = Tm.mean(axis=1)
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)

    out = {"gallery_ids": np.array(cohort), "feature_mode": np.array(used_feature_mode)}
    for part in ("val", "test"):
        arrs, owner, order = data[part]
        W = embed(model, arrs, device)
        Dt = (1.0 - W @ flatT.T).reshape(len(W), len(cohort), -1)                   # (N, G, 8)
        out[f"{part}_T"] = Dt.astype(np.float32)
        out[f"{part}_D_min"] = Dt.min(axis=2).astype(np.float32)
        out[f"{part}_D"] = (1.0 - W @ proto.T).astype(np.float32)
        out[f"{part}_owner"], out[f"{part}_time"] = owner, order
    np.savez(ensure_parent(a.out), **out)
    print(f"Saved {a.out}")
    print(f"[feature mode] {used_feature_mode}")

    # ---- same evaluation as every other script (threshold frozen on val, applied to test)
    frames = []
    for name, key in (("CNN prototype", "D"), ("CNN min-of-8", "D_min")):
        d = {"gallery_ids": out["gallery_ids"], "val_D": out[f"val_{key}"], "test_D": out[f"test_{key}"],
             "val_owner": out["val_owner"], "val_time": out["val_time"],
             "test_owner": out["test_owner"], "test_time": out["test_time"]}
        df = run(d, a.ks, 2)
        df.insert(0, "scorer", name)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    res.insert(1, "feature_mode", used_feature_mode)
    cols = ["scorer", "k", "seconds_of_walking", "val_EER_pct", "test_FAR_pct",
            "test_FRR_pct", "test_balanced_acc_pct", "test_diag_EER_pct"]
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(res[cols].to_string(index=False))
    print("\nCompare with matching k values from results/score_analysis/multi_window_fusion_results.csv.")
    res.to_csv(ensure_parent(a.results), index=False)
    print(f"Saved {a.results}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic smoke test, needs no data")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--dev-frac", type=float, default=0.2)
    ap.add_argument("--feature-mode", choices=("znorm_magnitude", "znorm_xyz", "dynamic_xyz"),
                    default="znorm_magnitude",
                    help="Input representation for real data; default preserves the prior magnitude setup.")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--out", default=str(SCORES_DIR / "scores_cnn.npz"))
    ap.add_argument("--results", default=str(EMBEDDING_RESULTS_DIR / "cnn_results.csv"))
    main(ap.parse_args())
