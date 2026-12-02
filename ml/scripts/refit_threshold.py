"""Refit the app threshold + calibration for a scoring rule ("max" or "proto") with an exported ONNX model.

proto = cosine to the normalised mean of the client's reference vectors (lecture slide 18, "average of vectors").
Validation writers pick the threshold (same recipe as export.py, demo refs without augmentation = what the app does);
test writers are only reported.

python ml/scripts/refit_threshold.py --onnx android/app/src/main/assets/sig_embedder_int8.onnx \
    --config android/app/src/main/assets/model_config.json --score proto --write
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from sigver.evaluate import demo_refs, embed_df, identification, summarize, verification  # noqa: E402
from sigver.export import OnnxEmbedder  # noqa: E402


def scores(m, ev, df, data, how, cpu):
    p, s, r = verification(ev, df, how=how, reps=10)
    ro = demo_refs(m, df, data, cpu, n_aug=0)
    p2, s2, r2 = verification(ev, df, how=how, reps=3, ref_override=ro)
    return (p, s, r), (p2, s2, r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--score", default="proto", choices=["max", "proto"])
    ap.add_argument("--write", action="store_true", help="update the config in place")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    df = pd.read_csv(Path(a.data) / "index.csv")
    va = df[df.split == "val"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    cpu = torch.device("cpu")
    m = OnnxEmbedder(a.onnx)
    res = {}
    for name, d in (("val", va), ("test", te)):
        e = embed_df(m, d, a.data, "photo", cpu, bs=64, workers=a.workers)
        for how in ("max", "proto"):
            (p, s, r), (p2, s2, r2) = scores(m, e, d, a.data, how, cpu)
            res[(name, how)] = dict(normal=summarize(p, s, r), demo=summarize(p2, s2, r2),
                                    both=(np.r_[p, p2], np.r_[s, s2], np.r_[r, r2]))
            n, dm = res[(name, how)]["normal"], res[(name, how)]["demo"]
            line = (f"{name:4} {how:5} | 3 signatures: EER all {n['EER_all']*100:.2f} skilled {n['EER_skilled']*100:.2f} "
                    f"random {n['EER_random']*100:.2f} | demo (1 signature x3): all {dm['EER_all']*100:.2f} "
                    f"skilled {dm['EER_skilled']*100:.2f} random {dm['EER_random']*100:.2f}")
            if name == "test":
                ident = identification(e, d, how=how, thr=res[("val", how)]["thr"])
                line += f" | ident top1 {ident.get('top1', 0)*100:.1f} unknown rejected {ident.get('unknown_reject', 0)*100:.1f}"
            else:
                pos, sk, rd = res[(name, how)]["both"]
                val = summarize(pos, sk, rd)
                res[(name, how)]["thr"] = val["thr_EER_skilled"]
                res[(name, how)]["val"] = val
                res[(name, how)]["lr"] = LogisticRegression().fit(
                    np.r_[pos, sk, rd][:, None], np.r_[np.ones(len(pos)), np.zeros(len(sk) + len(rd))])
                line += f" | thr {val['thr_EER_skilled']:.4f} strict {val['thr_FAR1_skilled']:.4f}"
            print(line, flush=True)
        # app-like check at the val threshold: FRR / FAR on test with 3 different signatures
    for how in ("max", "proto"):
        t = res[("val", how)]["thr"]
        pos, sk, rd = res[("test", how)]["both"]
        print(f"test at val threshold ({how}, {t:.4f}): genuine rejected {(pos < t).mean()*100:.1f}%  "
              f"forgeries accepted {(sk >= t).mean()*100:.1f}%  other people accepted {(rd >= t).mean()*100:.2f}%")

    if a.write:
        cfg = json.loads(Path(a.config).read_text())
        v, lr = res[("val", a.score)]["val"], res[("val", a.score)]["lr"]
        cfg.update(score=a.score, threshold=v["thr_EER_skilled"], threshold_strict=v["thr_FAR1_skilled"],
                   calib_a=float(lr.coef_[0, 0]), calib_b=float(lr.intercept_[0]))
        Path(a.config).write_text(json.dumps(cfg, indent=2))
        print("updated", a.config, {k: cfg[k] for k in ("score", "threshold", "threshold_strict", "calib_a", "calib_b")})


if __name__ == "__main__":
    main()
