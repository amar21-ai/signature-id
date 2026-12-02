"""Python <-> Android parity test.

1) make:  python ml/scripts/parity.py make   -> writes 20 simulated phone photos to android/app/src/main/assets/parity/
2) In the app: Settings > Parity test > Run. Then pull the results:
   adb pull /sdcard/Android/data/com.dsai.sigver/files/parity data/parity_android
3) check: python ml/scripts/parity.py check --android data/parity_android --onnx models/<model>.onnx
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
from sigver import augment as A  # noqa: E402
from sigver import preprocess as P  # noqa: E402

ASSETS = ROOT / "android" / "app" / "src" / "main" / "assets" / "parity"


def make(data, n=20):
    import cv2
    df = pd.read_csv(Path(data) / "index.csv")
    df = df[df.split == "test"].sample(n, random_state=1)
    ASSETS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    for k, rel in enumerate(df.path):
        ink = P.load_gray(Path(data) / rel)
        photo = A.render_photo(ink, rng)
        cv2.imwrite(str(ASSETS / f"p{k:02d}.png"), photo)
    # ruled notebook pages (exercise the ruled-line removal path)
    from eval_ruled import ruled_page
    for k, rel in enumerate(df.path[:10]):
        cv2.imwrite(str(ASSETS / f"r{k:02d}.png"), ruled_page(P.load_gray(Path(data) / rel), rng))
    print("wrote", n, "photos and 10 ruled pages to", ASSETS)


def check(android_dir, onnx_path, ref_path=None):
    """Two separate checks.
    1) preprocessing: Android image vs Python image (pixels).
    2) model: Android embedding vs the fp32 reference model run on the ANDROID image.
       (int8 math is not bit-identical across CPUs: x86 matches exactly, ARM phones differ slightly.)
    """
    import onnxruntime as ort
    android_dir = Path(android_dir)
    emb_a = json.loads((android_dir / "android_embeddings.json").read_text())
    sess = ort.InferenceSession(str(ref_path or onnx_path), providers=["CPUExecutionProvider"])

    def emb(img):
        e = sess.run(None, {"image": (img[None, None] / 255.0).astype(np.float32)})[0][0]
        return e / np.linalg.norm(e)

    worst_frac, worst_cos, worst_end = 0.0, 1.0, 1.0
    for name in sorted(emb_a):
        img = P.preprocess(P.load_gray(ASSETS / name))
        a_img = P.load_gray(android_dir / name)
        diff = np.abs(img.astype(int) - a_img.astype(int))
        frac = float((diff > 0).mean())
        ea = np.array(emb_a[name])
        cos_model = float(np.dot(emb(a_img), ea))      # same input, model only
        cos_end = float(np.dot(emb(img), ea))           # whole pipeline end to end
        worst_frac, worst_cos, worst_end = max(worst_frac, frac), min(worst_cos, cos_model), min(worst_end, cos_end)
        print(f"{name}: pixels differing {frac:.4f} (max diff {diff.max():3d}) | model cosine {cos_model:.4f} | end-to-end cosine {cos_end:.4f}")
    ok = worst_frac < 0.01 and worst_cos > 0.98 and worst_end > 0.98
    print(f"\nworst: pixels differing {worst_frac:.4f}, model cosine {worst_cos:.4f}, end-to-end cosine {worst_end:.4f}"
          f" -> {'PASS' if ok else 'FAIL'}  (limits: pixels < 1%, cosines > 0.98)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "check"])
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--android")
    ap.add_argument("--onnx")
    ap.add_argument("--ref", help="fp32 reference model (recommended for ARM phones)")
    a = ap.parse_args()
    make(a.data) if a.cmd == "make" else check(a.android, a.onnx, a.ref)
