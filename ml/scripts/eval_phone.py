"""Real-world accuracy from the app's Test mode folders.

Layout (pulled from the phone): <root>/<Name>_<id>/{enroll,genuine,forgery}/<t>_raw.jpg
The raw photo is the cropped capture, re-preprocessed here with the Python pipeline
(identical to the app, see parity.py). Every model given is scored the same way as the app:
max cosine between the query and the client's enrollment samples.

python ml/scripts/eval_phone.py data/phone_test/collect --onnx app=android/app/src/main/assets/sig_embedder_int8.onnx \
    teacher=models/bench/b_teacher_int8w.onnx --thr 0.7425
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from sigver import preprocess as P  # noqa: E402
from sigver.evaluate import eer      # noqa: E402

KINDS = ("enroll", "genuine", "forgery")


def load(root):
    data = {}
    for d in sorted(Path(root).iterdir()):
        if not (d / "enroll").is_dir() or d.name.startswith("selftest"):
            continue
        imgs = {k: [] for k in KINDS}
        for k in KINDS:
            for f in sorted((d / k).glob("*_raw.jpg")) if (d / k).is_dir() else []:
                try:
                    imgs[k].append((f.name, P.preprocess(cv2.imread(str(f)))))
                except P.NoInkError:
                    print(f"  no ink found: {d.name}/{k}/{f.name}")
        data[d.name] = imgs
    return data


def rates(pos, neg, thr):
    pos, neg = np.asarray(pos), np.asarray(neg)
    frr = float((pos < thr).mean()) if len(pos) else float("nan")
    far = float((neg >= thr).mean()) if len(neg) else float("nan")
    return frr, far


def evaluate(name, path, data, thr, how="proto"):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    def emb(x):
        e = sess.run(None, {inp: x.astype(np.float32)[None, None] / 255})[0][0]
        return e / np.linalg.norm(e)

    E = {c: {k: [emb(x) for _, x in v[k]] for k in KINDS} for c, v in data.items()}
    clients = [c for c in E if E[c]["enroll"]]
    refs = {c: np.stack(E[c]["enroll"]) for c in clients}
    if how == "proto":  # one normalised mean vector per client, like the app
        refs = {c: (r.mean(0) / np.linalg.norm(r.mean(0)))[None] for c, r in refs.items()}
    gen, forg, other, rows = [], [], [], []
    hits = n_id = 0
    for c in clients:
        g = [float((refs[c] @ q).max()) for q in E[c]["genuine"]]
        f = [float((refs[c] @ q).max()) for q in E[c]["forgery"]]
        gen += g; forg += f
        for o in clients:  # other people's genuine signatures checked against c ("random forgery")
            if o != c:
                other += [float((refs[c] @ q).max()) for q in E[o]["genuine"] + E[o]["enroll"]]
        for q in E[c]["genuine"]:  # identification: best client must be c and pass the threshold
            s = {o: float((refs[o] @ q).max()) for o in clients}
            best = max(s, key=s.get)
            hits += best == c and s[best] >= thr; n_id += 1
        rows.append((c, len(E[c]["enroll"]), g, f))

    print(f"\n=== {name}  ({Path(path).name}) ===")
    for c, ne, g, f in rows:
        fmt = lambda v: " ".join(f"{x:.2f}" for x in v) or "-"
        print(f"  {c:<24} enroll {ne} | genuine {fmt(g)} | forgery {fmt(f)}")
    frr, far_s = rates(gen, forg, thr)
    _, far_r = rates(gen, other, thr)
    print(f"  at threshold {thr:.3f}: genuine rejected {frr*100:.0f}% ({len(gen)})  "
          f"forgeries accepted {far_s*100:.0f}% ({len(forg)})  other people accepted {far_r*100:.0f}% ({len(other)})")
    if gen and forg:
        e, t = eer(np.array(gen), np.array(forg))
        print(f"  skilled EER {e*100:.1f}% at threshold {t:.3f}")
    if gen and other:
        e, t = eer(np.array(gen), np.array(other))
        print(f"  random  EER {e*100:.1f}% at threshold {t:.3f}")
    if n_id:
        print(f"  identification (correct client and accepted): {hits}/{n_id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--onnx", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--thr", type=float, default=0.7339, help="default threshold; per model use name=path@thr")
    ap.add_argument("--score", default="proto", choices=["max", "proto"])
    a = ap.parse_args()
    data = load(a.root)
    print("clients:", {c: {k: len(v[k]) for k in KINDS} for c, v in data.items()})
    for spec in a.onnx:
        name, path = spec.split("=", 1)
        path, thr = (path.rsplit("@", 1)[0], float(path.rsplit("@", 1)[1])) if "@" in path else (path, a.thr)
        evaluate(name, path, data, thr, a.score)


if __name__ == "__main__":
    main()
