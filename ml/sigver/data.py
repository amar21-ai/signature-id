"""Dataset index, writer-disjoint splits, P x K (+ forgeries) batch sampler."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from . import augment as A
from . import preprocess as P

# index.csv columns: path (relative to processed root), dataset, writer (globally unique), kind (G or F), split


def make_splits(df: pd.DataFrame, seed=0, fracs=(0.7, 0.1, 0.2)) -> pd.DataFrame:
    """Writer-disjoint train/val/test split, done per dataset."""
    rng = np.random.default_rng(seed)
    split = {}
    for ds, g in df.groupby("dataset"):
        writers = np.array(sorted(g.writer.unique()))
        rng.shuffle(writers)
        n = len(writers)
        n_tr, n_va = round(fracs[0] * n), round(fracs[1] * n)
        for i, w in enumerate(writers):
            split[w] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    df = df.copy()
    df["split"] = df.writer.map(split)
    return df


def load_ink(root: Path, rel: str) -> np.ndarray:
    return P.load_gray(Path(root) / rel)


class TrainSet(Dataset):
    """Returns (image tensor 1xHxW in 0..1, writer label, is_forgery)."""

    def __init__(self, df: pd.DataFrame, root, p_camera=0.5, strength=1.0, seed=0):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        writers = sorted(self.df.writer.unique())
        self.wid = {w: i for i, w in enumerate(writers)}
        self.labels = self.df.writer.map(self.wid).to_numpy()
        self.forg = (self.df.kind == "F").to_numpy()
        self.num_classes = len(writers)
        self.p_camera, self.strength, self.seed = p_camera, strength, seed
        self.epoch = 0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i, torch.randint(0, 2**31, ()).item()])
        ink = load_ink(self.root, self.df.path[i])
        img = None
        for _ in range(3):  # a rare random augmentation can break preprocessing; never let it kill a long run
            try:
                img = A.train_view(ink, rng, self.p_camera, self.strength)
                break
            except Exception as e:  # noqa: BLE001
                print(f"warning: augmentation failed on {self.df.path[i]}: {e!r}, retrying", flush=True)
        if img is None:  # fall back to the clean image of the same signature (same label)
            img = P.fit_canvas(P.crop_to_ink(ink))
        x = torch.from_numpy(img).float().div_(255).unsqueeze(0)
        return x, int(self.labels[i]), bool(self.forg[i])


class PKSampler(Sampler):
    """Each batch: P writers x K genuine + up to F skilled forgeries of each of those writers."""

    def __init__(self, labels, is_forgery, P=32, K=4, F=2, seed=0, batches=None):
        self.P, self.K, self.F = P, K, F
        self.gen, self.forg = {}, {}
        for i, (l, f) in enumerate(zip(labels, is_forgery)):
            (self.forg if f else self.gen).setdefault(int(l), []).append(i)
        self.writers = [w for w, v in self.gen.items() if len(v) >= 2]
        n_gen = sum(len(self.gen[w]) for w in self.writers)
        self.batches = batches or max(1, n_gen // (P * K))
        self.seed, self.epoch = seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        for _ in range(self.batches):
            ws = rng.choice(self.writers, size=min(self.P, len(self.writers)), replace=False)
            batch = []
            for w in ws:
                g = self.gen[w]
                batch += list(rng.choice(g, size=self.K, replace=len(g) < self.K))
                f = self.forg.get(w, [])
                if f and self.F:
                    batch += list(rng.choice(f, size=min(self.F, len(f)), replace=False))
            yield batch


class ViewSet(Dataset):
    """Deterministic evaluation views. mode 'clean' = scan as is, 'photo' = simulated phone photo."""

    def __init__(self, df, root, mode="clean", seed=123):
        self.df, self.root, self.mode, self.seed = df.reset_index(drop=True), Path(root), mode, seed

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        ink = load_ink(self.root, self.df.path[i])
        img = None
        if self.mode == "photo":
            rng = np.random.default_rng([self.seed, i])
            try:
                img = P.preprocess(A.render_photo(ink, rng))
            except P.NoInkError:
                img = None
        if img is None:
            img = P.fit_canvas(P.crop_to_ink(ink))
        return torch.from_numpy(img).float().div_(255).unsqueeze(0)
