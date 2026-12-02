"""Build the app self-test images (demo scenario) from test-split writers.

A: 3 simulated photos of ONE genuine signature (enrollment, like the doctor), a different genuine (must match),
   a skilled forgery (must be rejected). B: 3 genuine refs + 1 new genuine. Written to android assets/selftest.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from sigver import augment as A  # noqa: E402
from sigver import preprocess as P  # noqa: E402

DATA = ROOT / "data" / "processed"
OUT = ROOT / "android" / "app" / "src" / "main" / "assets" / "selftest"


def main(ds_a="asvar", ds_b="cedar"):
    df = pd.read_csv(DATA / "index.csv")
    te = df[df.split == "test"]
    rng = np.random.default_rng(11)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.png"):
        f.unlink()

    def photo(rel):
        return A.render_photo(P.load_gray(DATA / rel), rng)

    wa = te[(te.dataset == ds_a) & (te.kind == "F")].writer.iloc[0]
    ga = te[(te.writer == wa) & (te.kind == "G")].path.tolist()
    fa = te[(te.writer == wa) & (te.kind == "F")].path.tolist()
    for i in range(3):  # same physical signature photographed 3 times
        cv2.imwrite(str(OUT / f"A_ref{i}.png"), photo(ga[0]))
    cv2.imwrite(str(OUT / "A_new.png"), photo(ga[5]))
    cv2.imwrite(str(OUT / "A_forg.png"), photo(fa[0]))
    wb = te[te.dataset == ds_b].writer.iloc[0]
    gb = te[(te.writer == wb) & (te.kind == "G")].path.tolist()
    for i in range(3):
        cv2.imwrite(str(OUT / f"B_ref{i}.png"), photo(gb[i]))
    cv2.imwrite(str(OUT / "B_new.png"), photo(gb[6]))
    print("writers", wa, wb, "->", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
