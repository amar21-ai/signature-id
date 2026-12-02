"""Keep one writer id per group of duplicated writers (from check_dups.py), then redo the split."""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from sigver.data import make_splits  # noqa: E402

OUT = Path(os.environ.get("SIGVER_OUT", ROOT / "data" / "processed"))


def main():
    df = pd.read_csv(OUT / "index.csv")
    pairs = pd.read_csv(OUT / "dup_pairs.csv")
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pairs.w1, pairs.w2):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    drop = {w for w in parent if find(w) != w}
    print(f"dropping {len(drop)} duplicate writer ids, keeping {len({find(w) for w in parent})} representatives")
    df = df[~df.writer.isin(drop)].drop(columns="split")
    df = make_splits(df, seed=0)
    df.to_csv(OUT / "index.csv", index=False)
    print(df.groupby(["dataset", "split"]).writer.nunique().unstack())
    print("total writers:", df.writer.nunique(), " images:", len(df), " genuine:", (df.kind == "G").sum(), " forged:", (df.kind == "F").sum())


if __name__ == "__main__":
    main()
