"""Train the teacher or the student embedding network.

teacher:  python -m sigver.train --role teacher --backbone teacher --data DATA --out OUT
student:  python -m sigver.train --role student --backbone student --teacher OUT/teacher_best.pt ...
baseline: python -m sigver.train --role teacher --backbone student --loss contrastive ...
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader

from .data import PKSampler, TrainSet
from .evaluate import full_report
from .losses import SubCenterArcFace, contrastive_pairs, distill_loss, forgery_aware_triplet
from .model import SigEmbedder, load_embedder


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["teacher", "student"], default="teacher")
    ap.add_argument("--backbone", default="teacher")
    ap.add_argument("--teacher", default=None, help="teacher checkpoint (student role)")
    ap.add_argument("--loss", choices=["arc_triplet", "contrastive", "triplet"], default="arc_triplet")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default="", help="comma list of datasets to leave out of training")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--F", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone_mult", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--w_arc", type=float, default=1.0)
    ap.add_argument("--w_tri", type=float, default=1.0)
    ap.add_argument("--w_kd", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--p_camera", type=float, default=0.5)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop epoch after N steps")
    ap.add_argument("--val_every", type=int, default=1)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", choices=["all", "skilled"], default="all", help="val EER used to pick the best checkpoint")
    return ap.parse_args()


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(Path(a.data) / "index.csv")
    excl = [x for x in a.exclude.split(",") if x]
    tr = df[(df.split == "train") & ~df.dataset.isin(excl)]
    va = df[df.split == "val"]
    print(f"train {len(tr)} imgs / {tr.writer.nunique()} writers, val {len(va)} / {va.writer.nunique()}", flush=True)

    ds = TrainSet(tr, a.data, p_camera=a.p_camera, seed=a.seed)
    sampler = PKSampler(ds.labels, ds.forg, a.P, a.K, a.F, seed=a.seed)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, pin_memory=True,
                    persistent_workers=a.workers > 0)

    model = SigEmbedder(a.backbone, a.emb).to(dev)
    arc = SubCenterArcFace(a.emb, ds.num_classes).to(dev)
    teacher = load_embedder(a.teacher).to(dev) if a.role == "student" else None
    groups = model.param_groups(a.lr, a.backbone_mult) + [{"params": arc.parameters(), "lr": a.lr, "weight_decay": 0}]
    opt = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = a.max_steps or len(sampler)
    total = a.epochs * steps_per_epoch
    warm = a.warmup * steps_per_epoch
    amp = dev.type == "cuda" and model.amp_ok
    t_amp = dev.type == "cuda" and teacher is not None and teacher.amp_ok
    print(f"mixed precision: {amp}", flush=True)
    scaler = torch.amp.GradScaler(enabled=amp)
    ema = ModelEmaV3(model, decay=0.999)

    best, bad, hist = 9.0, 0, []
    step = 0
    for ep in range(a.epochs):
        model.train()
        sampler.set_epoch(ep)
        ds.epoch = ep
        t0, logs = time.time(), []
        for it, (x, y, f) in enumerate(dl):
            if a.max_steps and it >= a.max_steps:
                break
            lr_f = step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_f
            x, y, f = x.to(dev, non_blocking=True), y.to(dev), f.to(dev)
            with torch.autocast(dev.type, enabled=amp):
                e = model(x)
            e = e.float()
            parts = {}
            if a.loss == "contrastive":
                parts["con"] = contrastive_pairs(e, y, f)
            else:
                g = ~f
                if a.loss == "arc_triplet" and g.any():
                    parts["arc"] = a.w_arc * arc(e[g], y[g])
                tl, active = forgery_aware_triplet(e, y, f, a.margin)
                parts["tri"] = a.w_tri * tl
            if teacher is not None:
                with torch.no_grad(), torch.autocast(dev.type, enabled=t_amp):
                    te = teacher(x).float()
                parts["kd"] = a.w_kd * distill_loss(e, te)
            loss = sum(parts.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            step += 1
            logs.append({k: v.item() for k, v in parts.items()})
            if it % 50 == 0:
                print(f"ep {ep} it {it}/{steps_per_epoch} " + " ".join(f"{k}={v.item():.3f}" for k, v in parts.items()), flush=True)
        mean = {k: float(np.mean([l[k] for l in logs])) for k in logs[0]} if logs else {}
        rec = {"epoch": ep, "time": round(time.time() - t0), **mean}
        if (ep + 1) % a.val_every == 0 or ep == a.epochs - 1:
            r = full_report(ema.module, va, a.data, dev, a.workers, quick=True)["photo/max"]
            rec.update(val_EER_all=r["EER_all"], val_EER_skilled=r.get("EER_skilled"), val_EER_random=r["EER_random"])
            ck = {"model": ema.module.state_dict(), "backbone": a.backbone, "emb_dim": a.emb, "args": vars(a), "epoch": ep, "val": r}
            torch.save(ck, out / f"{a.role}_last.pt")
            score = r["EER_skilled"] if a.select == "skilled" else r["EER_all"]
            if score < best:
                best, bad = score, 0
                torch.save(ck, out / f"{a.role}_best.pt")
            else:
                bad += 1
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        (out / f"{a.role}_history.json").write_text(json.dumps(hist, indent=1))
        if bad >= a.patience:
            print("early stop", flush=True)
            break
    print(f"best val EER_{a.select} {best:.4f}")


if __name__ == "__main__":
    main()
