"""Convert all raw datasets into one processed set + index.csv.

For every image: preprocess.extract_ink -> crop_to_ink -> limit longest side to 640 -> PNG.
Writers get global ids like "cedar_12". Then:
  - duplicate check: writers of the aggregated "combined" dataset that are copies of
    writers from the other datasets are removed (otherwise the same person could be
    in train and test)
  - writer-disjoint train/val/test split per dataset

python ml/scripts/build_index.py
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from sigver import preprocess as P  # noqa: E402

RAW = Path(os.environ.get("SIGVER_RAW", ROOT / "data" / "raw"))
OUT = Path(os.environ.get("SIGVER_OUT", ROOT / "data" / "processed"))
IMG = re.compile(r"\.(png|jpe?g|tif|tiff|bmp)$", re.I)
STORE_MAX = 640
WORKERS = int(os.environ.get("SIGVER_WORKERS", 6))  # each worker needs memory


def files(d):
    return sorted(p for p in Path(d).rglob("*") if IMG.search(p.name))


# ---------------------------------------------------------------- dataset parsers -> (path, dataset, writer, kind)

def parse_asvar():
    base = RAW / "asvar"
    for p in files(base / "HandSign-Arabia-Real"):
        yield p, "asvar", p.parent.name, "G"
    for p in files(base / "HandSign-Arabia-Forg"):
        yield p, "asvar", p.parent.name.replace("_forg", ""), "F"


def parse_utsig():
    base = next((RAW / "utsig").rglob("Genuine")).parent
    for p in files(base / "Genuine"):
        yield p, "utsig", p.parent.name, "G"
    for p in files(base / "Forgery"):  # Skilled, Simple, Opposite Hand -> all negatives of that writer
        yield p, "utsig", p.parent.name, "F"


def parse_bhsig():
    for p in files(RAW / "cedar_bhsig"):
        m = re.match(r"([BH])-S-(\d+)-([GF])-\d+", p.stem)
        if m:
            ds = "bhsig_bengali" if m[1] == "B" else "bhsig_hindi"
            yield p, ds, str(int(m[2])), m[3]


def parse_cedar():
    for p in files(RAW / "cedar_bhsig"):
        m = re.match(r"(original|forgeries)_(\d+)_\d+", p.stem)
        if m:
            yield p, "cedar", m[2], "G" if m[1] == "original" else "F"


def parse_combined():
    for p in files(RAW / "combined"):
        m = re.fullmatch(r"(\d+)(_forg)?", p.parent.name)
        if m:
            yield p, "combined", m[1], "F" if m[2] else "G"


def parse_arabic2():
    """Layout: {train,test}/.../<writer>/<writer>_<n>.jpeg, genuine only (no forgeries)."""
    for p in files(RAW / "arabic2"):
        if re.fullmatch(r"\d+", p.parent.name):
            yield p, "arabic2", p.parent.name, "G"


PARSERS = [parse_asvar, parse_utsig, parse_bhsig, parse_cedar, parse_combined]  # arabic2 = exact copy of ASVAR, not used


# ---------------------------------------------------------------- processing

def process_one(job):
    src, rel = job
    out = OUT / rel
    if out.exists():
        return rel, True
    try:
        ink = P.crop_to_ink(P.extract_ink(P.load_gray(src)))
    except Exception:  # unreadable or empty image
        return rel, False
    s = max(ink.shape)
    if s > STORE_MAX:
        f = STORE_MAX / s
        ink = cv2.resize(ink, (max(1, P.rnd(ink.shape[1] * f)), max(1, P.rnd(ink.shape[0] * f))), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", ink)[1].tofile(str(out))
    return rel, True


def thumb(path):
    x = P.fit_canvas(P.crop_to_ink(P.load_gray(path)), 32, 64).astype(np.float32).ravel()
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


def dedup_combined(df, sim_thr=0.97, frac_thr=0.3):
    """Drop 'combined' writers whose genuine images are near-copies of images in the other datasets."""
    import torch
    comb = df[(df.dataset == "combined") & (df.kind == "G")]
    other = df[(df.dataset != "combined") & (df.kind == "G")]
    if comb.empty or other.empty:
        return df
    with ProcessPoolExecutor(WORKERS) as ex:
        tc = np.stack(list(ex.map(thumb, [OUT / p for p in comb.path], chunksize=64)))
        to = np.stack(list(ex.map(thumb, [OUT / p for p in other.path], chunksize=64)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    A, B = torch.from_numpy(tc).to(dev), torch.from_numpy(to).to(dev)
    best, arg = [], []
    for i in range(0, len(A), 4096):
        s = A[i:i + 4096] @ B.T
        v, j = s.max(1)
        best.append(v.cpu()); arg.append(j.cpu())
    best, arg = torch.cat(best).numpy(), torch.cat(arg).numpy()
    comb = comb.assign(dup=best >= sim_thr, src=other.dataset.to_numpy()[arg])
    per_w = comb.groupby("writer").dup.mean()
    bad = per_w[per_w >= frac_thr].index
    print(f"combined: {len(per_w)} writers, {len(bad)} are copies of other datasets -> removed")
    print("  sources of the copies:", comb[comb.writer.isin(bad)].src.value_counts().to_dict())
    return df[~df.writer.isin(bad)]


def main():
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    rows = []
    for parse in PARSERS:
        if only and parse.__name__.replace("parse_", "") not in only:
            continue
        try:
            got = list(parse())
        except (StopIteration, FileNotFoundError):
            got = []
        print(f"{parse.__name__}: {len(got)} images")
        rows += got
    jobs, meta = [], []
    for k, (p, ds, w, kind) in enumerate(rows):
        rel = f"{ds}/{w}/{kind}_{k:06d}.png"
        jobs.append((p, rel))
        meta.append((rel, ds, f"{ds}_{w}", kind))
    ok = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, (rel, good) in enumerate(ex.map(process_one, jobs, chunksize=32)):
            ok[rel] = good
            if i % 2000 == 0:
                print(f"  processed {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(meta, columns=["path", "dataset", "writer", "kind"])
    bad = (~df.path.map(ok)).sum()
    df = df[df.path.map(ok)]
    print(f"failed images: {bad}")
    # writers need >= 4 genuine (3 refs + 1 query) to be useful
    ng = df[df.kind == "G"].groupby("writer").size()
    df = df[df.writer.isin(ng[ng >= 4].index)]
    df = dedup_combined(df)
    from sigver.data import make_splits  # imports torch, so only in the main process
    df = make_splits(df, seed=0)
    df.to_csv(OUT / "index.csv", index=False)
    print(df.groupby(["dataset", "split"]).writer.nunique().unstack())
    print(df.groupby(["dataset", "kind"]).size().unstack())


if __name__ == "__main__":
    main()
