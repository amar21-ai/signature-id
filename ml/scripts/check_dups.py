"""Find writers that appear twice under different ids (near-identical genuine images)."""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
sys.path.insert(0, str(ROOT / "ml"))
from build_index import OUT, thumb  # noqa: E402


def main(thr=0.97):
    import torch
    df = pd.read_csv(OUT / "index.csv")
    g = df[df.kind == "G"].reset_index(drop=True)
    with ProcessPoolExecutor(6) as ex:
        T = np.stack(list(ex.map(thumb, [OUT / p for p in g.path], chunksize=64)))
    X = torch.from_numpy(T).cuda()
    w = g.writer.to_numpy()
    pairs = Counter()
    for i in range(0, len(X), 2048):
        s = X[i:i + 2048] @ X.T
        s[torch.arange(s.shape[0]), torch.arange(i, i + s.shape[0])] = 0
        v, j = s.max(1)
        for a, b, val in zip(range(i, i + len(v)), j.cpu().numpy(), v.cpu().numpy()):
            if val >= thr and w[a] != w[b]:
                pairs[tuple(sorted((w[a], w[b])))] += 1
    print("writer pairs sharing near-identical genuine images:", len(pairs))
    for (a, b), n in pairs.most_common(15):
        print(f"  {a} <-> {b}: {n} images")
    pd.DataFrame([(a, b, n) for (a, b), n in pairs.items()], columns=["w1", "w2", "n"]).to_csv(OUT / "dup_pairs.csv", index=False)


if __name__ == "__main__":
    main()
