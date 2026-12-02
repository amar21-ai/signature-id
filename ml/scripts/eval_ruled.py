"""Ruled-paper test: test-writer signatures placed on simulated notebook pages.

Compares the preprocessing with and without the ruled-line step (same model).
python ml/scripts/eval_ruled.py --onnx android/app/src/main/assets/sig_embedder_int8.onnx
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, onnxruntime as ort
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from sigver import preprocess as P  # noqa: E402
from sigver.evaluate import eer      # noqa: E402


def ruled_page(ink, rng):
    """Ink crop (bg 0, ink bright) -> photo-like grayscale ruled notebook page."""
    H, W = 1400, 1000
    paper = rng.uniform(200, 235)
    page = np.full((H, W), paper, np.float32)
    gap = rng.uniform(38, 60)
    y0 = rng.uniform(80, 140)
    slope = np.tan(np.deg2rad(rng.uniform(-3, 3)))
    bend = rng.uniform(-6, 6)
    lv = rng.uniform(110, 170)
    xs = np.arange(W)
    while y0 < H - 20:
        ys = y0 + slope * (xs - W / 2) + bend * ((xs - W / 2) / (W / 2)) ** 2
        for x, y in zip(xs, ys):
            yi = int(round(y))
            if 0 <= yi < H - 1:
                page[yi:yi + 2, x] = lv
        y0 += gap
    page[:, int(W * 0.08):int(W * 0.08) + 2] = lv  # margin line
    w_t = int(W * rng.uniform(0.3, 0.55))
    h_t = max(1, int(ink.shape[0] * w_t / ink.shape[1]))
    if h_t > H * 0.35:
        h_t = int(H * 0.35); w_t = int(ink.shape[1] * h_t / ink.shape[0])
    s = cv2.resize(ink, (w_t, h_t), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = int(rng.uniform(0.15, 0.95 - w_t / W) * W) if w_t / W < 0.8 else int(0.1 * W)
    y = int(rng.uniform(0.25, 0.65) * H)
    region = page[y:y + h_t, x:x + w_t]
    pen = rng.uniform(20, 70)
    page[y:y + h_t, x:x + w_t] = region * (1 - s) + pen * s
    shade = np.linspace(rng.uniform(0.85, 1.0), rng.uniform(0.85, 1.0), W)[None, :]
    page = page * shade + rng.normal(0, 3, page.shape)
    page = cv2.GaussianBlur(np.clip(page, 0, 255).astype(np.uint8), (3, 3), 0)
    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--writers", type=int, default=60)
    a = ap.parse_args()
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])

    def emb(x):
        e = sess.run(None, {"image": x.astype(np.float32)[None, None] / 255})[0][0]
        return e / np.linalg.norm(e)

    def old_pre(img):  # pipeline without the ruled-line step
        g = P.limit_size(P.to_gray(img)); norm = P.flatten_illumination(g)
        m = P.clean_mask(P.remove_border_lines(P.ink_mask(norm)))
        return P.fit_canvas(P.crop_to_ink(P.ink_image(norm, m)))

    df = pd.read_csv(ROOT / "data/processed/index.csv")
    te = df[df.split == "test"]
    rng = np.random.default_rng(0)
    ws = [w for w in te.writer.unique() if (te[(te.writer == w)].kind == "F").sum() >= 2]
    ws = list(rng.permutation(ws)[: a.writers])
    E = {"old": {}, "new": {}}
    for w in ws:
        g = te[(te.writer == w) & (te.kind == "G")].path.tolist()[:6]
        f = te[(te.writer == w) & (te.kind == "F")].path.tolist()[:2]
        for kind, paths in (("G", g), ("F", f)):
            for p in paths:
                page = ruled_page(cv2.imread(str(ROOT / "data/processed" / p), 0), rng)
                for name, fn in (("old", old_pre), ("new", P.preprocess)):
                    try:
                        e = emb(fn(page))
                    except P.NoInkError:
                        e = np.zeros(256, np.float32)
                    E[name].setdefault(w, {"G": [], "F": []})[kind].append(e)
    for name in ("old", "new"):
        pos, sk, rnd_ = [], [], []
        for w in ws:
            refs = np.stack(E[name][w]["G"][:3])
            pos += [float((refs @ q).max()) for q in E[name][w]["G"][3:]]
            sk += [float((refs @ q).max()) for q in E[name][w]["F"]]
            for o in ws:
                if o != w:
                    rnd_.append(float((refs @ E[name][o]["G"][3]).max()))
        pos, sk, rnd_ = map(np.array, (pos, sk, rnd_))
        print(f"{name}: EER skilled {eer(pos, sk)[0]*100:.1f}%  random {eer(pos, rnd_)[0]*100:.1f}%  "
              f"| genuine mean {pos.mean():.2f}  other-people mean {rnd_.mean():.2f}  "
              f"| other-people above app threshold 0.707: {(rnd_ >= 0.707).mean()*100:.1f}%  genuine below: {(pos < 0.707).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
