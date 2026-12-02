"""Few-shot evaluation protocols and metrics.

Verification: per test writer, 3 random genuine references; positives = the other
genuine, skilled negatives = that writer's forgeries, random negatives = other
writers' genuine. Repeated `reps` times.

Identification: gallery of known writers (3 refs each), queries = their other
genuine signatures; 20% of writers are held out as "unknown" for open-set rejection.

Demo protocol: references = 3 simulated photos of ONE genuine signature (what the
doctor will do), optionally expanded with enrollment augmentation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from . import augment as A
from . import preprocess as P
from .data import ViewSet, load_ink

SCORES = ("max", "mean", "proto")


# ---------------------------------------------------------------- embedding

@torch.no_grad()
def embed_tensors(model, x, device, bs=256):
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda" and getattr(model, "amp_ok", False)):
            out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_df(model, df, root, mode, device, bs=128, workers=4, seed=123):
    dl = DataLoader(ViewSet(df, root, mode, seed), batch_size=bs, num_workers=workers)
    out = []
    for xb in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda" and getattr(model, "amp_ok", False)):
            out.append(model(xb.to(device)).float().cpu())
    e = torch.cat(out).numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def to_batch(imgs):
    return torch.from_numpy(np.stack(imgs)).float().div_(255).unsqueeze(1)


# ---------------------------------------------------------------- scoring

def score(q, refs, how="max"):
    """q: (n, d) queries, refs: (r, d) references of one writer -> (n,) scores."""
    if how == "proto":
        p = refs.mean(0)
        return q @ (p / np.linalg.norm(p))
    s = q @ refs.T
    return s.max(1) if how == "max" else s.mean(1)


def eer(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def rates_at(pos, neg, t):
    return {"FRR": float((pos < t).mean()), "FAR": float((neg >= t).mean())}


def threshold_at_far(neg, far):
    return float(np.quantile(neg, 1 - far))


def summarize(pos, skilled, rand):
    neg = np.r_[skilled, rand]
    out = {"n_pos": len(pos), "n_skilled": len(skilled), "n_random": len(rand)}
    out["AUC_all"] = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
    out["EER_all"], out["thr_EER_all"] = eer(pos, neg)
    out["EER_random"], _ = eer(pos, rand)
    if len(skilled):
        out["EER_skilled"], out["thr_EER_skilled"] = eer(pos, skilled)
        t1 = threshold_at_far(skilled, 0.01)
        out["thr_FAR1_skilled"] = t1
        out["at_FAR1_skilled"] = {**rates_at(pos, skilled, t1), "FAR_random": float((rand >= t1).mean())}
    return out


# ---------------------------------------------------------------- protocols

def verification(emb, df, n_refs=3, reps=10, how="max", n_rand=20, seed=0, ref_override=None):
    """Returns pos, skilled, random score arrays.

    ref_override: optional dict writer -> list of (refs_emb, used_row_indices) per rep.
    """
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    by_w = {w: (g.index[g.kind == "G"].to_numpy(), g.index[g.kind == "F"].to_numpy()) for w, g in df.groupby("writer")}
    writers = list(by_w)
    pos, sk, rd = [], [], []
    for r in range(reps):
        for w in writers:
            gi, fi = by_w[w]
            if len(gi) < n_refs + 1:
                continue
            if ref_override is not None:
                refs, used = ref_override[w][r]
                qi = np.setdiff1d(gi, used)
            else:
                perm = rng.permutation(gi)
                ri, qi = perm[:n_refs], perm[n_refs:]
                refs = emb[ri]
            pos.append(score(emb[qi], refs, how))
            if len(fi):
                sk.append(score(emb[fi], refs, how))
            others = [x for x in writers if x != w]
            ow = rng.choice(others, size=min(n_rand, len(others)), replace=False)
            ri2 = np.array([rng.choice(by_w[o][0]) for o in ow])
            rd.append(score(emb[ri2], refs, how))
    cat = lambda a: np.concatenate(a) if a else np.zeros(0)
    return cat(pos), cat(sk), cat(rd)


def identification(emb, df, n_refs=3, reps=5, how="max", unknown_frac=0.2, thr=None, seed=0):
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    gen = df[df.kind == "G"]
    writers = np.array(sorted(gen.writer.unique()))
    res = {"top1": [], "top5": [], "known_accept": [], "unknown_reject": []}
    for _ in range(reps):
        perm = rng.permutation(writers)
        n_unk = int(unknown_frac * len(writers))
        unknown, known = perm[:n_unk], perm[n_unk:]
        refs, q_idx, q_lab = [], [], []
        for k, w in enumerate(known):
            gi = rng.permutation(gen.index[gen.writer == w].to_numpy())
            refs.append(emb[gi[:n_refs]])
            q_idx += list(gi[n_refs:])
            q_lab += [k] * len(gi[n_refs:])
        S = np.stack([score(emb[q_idx], R, how) for R in refs], 1)  # (nq, n_known)
        order = np.argsort(-S, 1)
        q_lab = np.array(q_lab)
        res["top1"].append((order[:, 0] == q_lab).mean())
        res["top5"].append((order[:, :5] == q_lab[:, None]).any(1).mean())
        if thr is not None and n_unk:
            best = S.max(1)
            res["known_accept"].append(((order[:, 0] == q_lab) & (best >= thr)).mean())
            ui = gen.index[gen.writer.isin(unknown)].to_numpy()
            Su = np.stack([score(emb[ui], R, how) for R in refs], 1).max(1)
            res["unknown_reject"].append((Su < thr).mean())
    return {k: float(np.mean(v)) for k, v in res.items() if v}


def demo_refs(model, df, root, device, reps=3, n_photos=3, n_aug=0, seed=7):
    """For each writer and rep: refs = n_photos simulated photos of ONE genuine signature (+ aug views)."""
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    out = {}
    for w, g in df.groupby("writer"):
        gi = g.index[g.kind == "G"].to_numpy()
        out[w] = []
        for _ in range(reps):
            i = int(rng.choice(gi))
            ink = load_ink(root, df.path[i])
            views = []
            for _ in range(n_photos):
                try:
                    photo_ink = P.crop_to_ink(P.extract_ink(A.render_photo(ink, rng)))
                except P.NoInkError:
                    photo_ink = ink
                views.append(P.fit_canvas(photo_ink))
                if n_aug:
                    views += A.enrollment_views(photo_ink, rng, n_aug)
            e = embed_tensors(model, to_batch(views), device)
            out[w].append((e / np.linalg.norm(e, axis=1, keepdims=True), np.array([i])))
    return out


def full_report(model, df, root, device, workers=4, quick=False):
    """Everything we report. quick=True for per-epoch validation."""
    model.eval()
    rep = {}
    reps = 3 if quick else 10
    for mode in (("photo",) if quick else ("clean", "photo")):
        emb = embed_df(model, df, root, mode, device, workers=workers)
        for how in (("max",) if quick else SCORES):
            p, s, r = verification(emb, df, reps=reps, how=how)
            rep[f"{mode}/{how}"] = summarize(p, s, r)
        if not quick:
            t = rep[f"{mode}/max"]["thr_EER_all"]
            rep[f"{mode}/ident"] = identification(emb, df, thr=t)
            for k in (1, 2, 3, 5):
                p, s, r = verification(emb, df, n_refs=k, reps=reps, how="max")
                rep[f"{mode}/refs{k}"] = summarize(p, s, r)
    if not quick:
        emb = embed_df(model, df, root, "photo", device, workers=workers)
        for n_aug in (0, 4):
            ro = demo_refs(model, df, root, device, n_aug=n_aug)
            for how in SCORES:
                p, s, r = verification(emb, df, reps=3, how=how, ref_override=ro)
                rep[f"demo/aug{n_aug}/{how}"] = summarize(p, s, r)
    return rep


def main():
    from .model import load_embedder
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="processed data root (has index.csv)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_embedder(a.ckpt).to(dev)
    df = pd.read_csv(Path(a.data) / "index.csv")
    df = df[df.split == a.split]
    rep = {"all": full_report(model, df, a.data, dev, a.workers)}
    for ds, g in df.groupby("dataset"):
        emb = embed_df(model, g, a.data, "photo", dev, workers=a.workers)
        rep[ds] = summarize(*verification(emb, g, how="max"))
    txt = json.dumps(rep, indent=2)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
