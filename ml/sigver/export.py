"""Export the student to ONNX (fp32 + int8), check parity, pick the threshold, write the app config.

python -m sigver.export --ckpt OUT/student_best.pt --data DATA --out models/
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.linear_model import LogisticRegression

from . import preprocess as P
from .data import ViewSet
from .evaluate import demo_refs, embed_df, summarize, verification
from .model import load_embedder


class OnnxEmbedder(torch.nn.Module):
    """Wraps an onnx session so evaluate.py can use it like a torch model."""

    def __init__(self, path):
        super().__init__()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def forward(self, x):
        return torch.from_numpy(self.sess.run(None, {"image": x.cpu().numpy().astype(np.float32)})[0])


def views(df, root, mode="photo"):
    vs = ViewSet(df, root, mode)
    return np.stack([vs[i].numpy() for i in range(len(vs))])  # (n,1,H,W)


class Reader(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter([{"image": x[i:i + 1]} for i in range(len(x))])

    def get_next(self):
        return next(self.it, None)


def embed_np(model, x):
    with torch.no_grad():
        e = model(torch.from_numpy(x)).numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--version", default="1")
    ap.add_argument("--max_writers", type=int, default=0, help="debug: evaluate on a subset of writers")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.data) / "index.csv")
    va, te = df[df.split == "val"], df[df.split == "test"]
    if a.max_writers:
        pick = lambda d: d[d.writer.isin(pd.Series(d.writer.unique()).sample(min(a.max_writers, d.writer.nunique()), random_state=0))]
        va, te = pick(va), pick(te)
    va, te = va.reset_index(drop=True), te.reset_index(drop=True)
    cpu = torch.device("cpu")
    emb = lambda m, d: embed_df(m, d, a.data, "photo", cpu, bs=64, workers=a.workers)

    model = load_embedder(a.ckpt).cpu().eval()
    fp32 = out / "sig_embedder_fp32.onnx"
    dummy = torch.zeros(1, 1, P.OUT_H, P.OUT_W)
    torch.onnx.export(model, dummy, fp32, input_names=["image"], output_names=["embedding"],
                      dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False)

    # int8: try several calibration methods, keep the one closest to fp32 (judged on held-out val images)
    tr = df[df.split == "train"].sample(a.calib, random_state=0).reset_index(drop=True)
    xc = views(tr, a.data).astype(np.float32)
    xchk = views(va.sample(min(300, len(va)), random_state=1).reset_index(drop=True), a.data).astype(np.float32)
    e_ref = embed_np(model, xchk)
    pre = out / "sig_embedder_pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    int8 = out / "sig_embedder_int8.onnx"
    best_cos, quant_log = -1.0, {}
    for meth in (CalibrationMethod.MinMax, CalibrationMethod.Percentile, CalibrationMethod.Entropy):
        cand = out / f"cand_{meth.name}.onnx"
        try:
            quantize_static(str(pre), str(cand), Reader(xc), quant_format=QuantFormat.QDQ, calibrate_method=meth,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                            extra_options={"CalibPercentile": 99.99} if meth == CalibrationMethod.Percentile else {})
        except Exception as e:  # some methods can fail on some graphs
            quant_log[meth.name] = f"failed: {e}"
            continue
        c = float((embed_np(OnnxEmbedder(cand), xchk) * e_ref).sum(1).mean())
        quant_log[meth.name] = c
        print(f"int8 {meth.name}: mean cosine to fp32 {c:.4f}", flush=True)
        if c > best_cos:
            best_cos = c
            cand.replace(int8)
        else:
            cand.unlink()
    pre.unlink()

    # parity and accuracy (streamed in batches, the test set does not fit in memory at once)
    report = {}
    e_torch_t = emb(model, te)
    xt = views(te.head(50), a.data).astype(np.float32)
    for name, path in (("fp32", fp32), ("int8", int8)):
        m = OnnxEmbedder(path)
        e_t = emb(m, te)
        report[name] = {
            "size_MB": round(path.stat().st_size / 2**20, 2),
            "cos_vs_torch_min": float((e_t * e_torch_t).sum(1).min()),
            "cos_vs_torch_mean": float((e_t * e_torch_t).sum(1).mean()),
            "test_photo_max": summarize(*verification(e_t, te, how="max")),
        }
        t0 = time.perf_counter()
        for i in range(len(xt)):
            m.sess.run(None, {"image": xt[i:i + 1]})
        report[name]["cpu_ms_per_image"] = round((time.perf_counter() - t0) / len(xt) * 1000, 2)
    report["torch_test_photo_max"] = summarize(*verification(e_torch_t, te, how="max"))
    report["int8_calibration_cosines"] = quant_log
    # int8 only if it is practically lossless; fp32 is only ~25 MB more and the demo matters more than size
    d_eer = report["int8"]["test_photo_max"]["EER_all"] - report["fp32"]["test_photo_max"]["EER_all"]
    use = "int8" if (d_eer < 0.005 and report["int8"]["cos_vs_torch_mean"] >= 0.98) else "fp32"

    # threshold + calibration on validation (with the deployed model), demo-like refs included
    m = OnnxEmbedder(int8 if use == "int8" else fp32)
    ev = emb(m, va)
    p, s, r = verification(ev, va, how="max", reps=10)
    ro = demo_refs(m, va, a.data, cpu, n_aug=4)
    p2, s2, r2 = verification(ev, va, how="max", reps=3, ref_override=ro)
    pos, neg = np.r_[p, p2], np.r_[s, r, s2, r2]
    val = summarize(pos, np.r_[s, s2], np.r_[r, r2])
    lr = LogisticRegression().fit(np.r_[pos, neg][:, None], np.r_[np.ones(len(pos)), np.zeros(len(neg))])
    cfg = {
        "model_file": (int8 if use == "int8" else fp32).name,
        "model_version": a.version,
        "input_h": P.OUT_H, "input_w": P.OUT_W, "emb_dim": int(ev.shape[1]),
        "score": "max",
        "threshold": val.get("thr_EER_skilled", val["thr_EER_all"]),  # balance on skilled forgeries (the hard case)
        "threshold_strict": val.get("thr_FAR1_skilled", val["thr_EER_all"]),
        "calib_a": float(lr.coef_[0, 0]), "calib_b": float(lr.intercept_[0]),
        "enroll_aug_views": 0,  # augmented copies helped forgeries as much as genuine (phone test 2026-11-20)
        "enroll_min_ref_sim": float(np.quantile(p, 0.01)),
        "preprocess": {k: getattr(P, k) for k in ("MAX_SIDE", "BG_KERNEL", "OTSU_MAX", "MIN_AREA_FRAC", "MAIN_FRAC",
                                                   "NEAR_FRAC", "INK_PERCENTILE", "CROP_MARGIN")},
    }
    report["val_for_threshold"] = val
    report["chosen"] = use
    (out / "model_config.json").write_text(json.dumps(cfg, indent=2))
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
