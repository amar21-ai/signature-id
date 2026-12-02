"""Losses: sub-center ArcFace, forgery-aware batch-hard triplet, relational distillation."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFace(nn.Module):
    """Sub-center ArcFace (Deng et al. 2020). Applied to genuine signatures only."""

    def __init__(self, emb_dim, num_classes, k=3, s=30.0, m=0.3):
        super().__init__()
        self.W = nn.Parameter(torch.randn(num_classes * k, emb_dim) * 0.01)
        self.k, self.s, self.m, self.C = k, s, m, num_classes
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th, self.mm = math.cos(math.pi - m), math.sin(math.pi - m) * m

    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb), F.normalize(self.W)).view(-1, self.C, self.k).amax(2)
        cos = cos.clamp(-1 + 1e-7, 1 - 1e-7)
        sin = torch.sqrt(1 - cos * cos)
        phi = cos * self.cos_m - sin * self.sin_m
        phi = torch.where(cos > self.th, phi, cos - self.mm)
        onehot = F.one_hot(labels, self.C).to(cos.dtype)
        logits = self.s * (onehot * phi + (1 - onehot) * cos)
        return F.cross_entropy(logits, labels)


def forgery_aware_triplet(emb, labels, is_forgery, margin=0.25):
    """Batch-hard triplet on cosine distance.

    Anchors: genuine samples. Positives: genuine of the same writer.
    Negatives: any sample of another writer, or a forgery of the same writer.
    Returns (loss, fraction of active triplets).
    """
    d = 1 - emb @ emb.t()
    same = labels[:, None] == labels[None, :]
    gen = ~is_forgery
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos = same & gen[None, :] & gen[:, None] & ~eye
    neg = (~same) | (same & is_forgery[None, :])
    neg = neg & gen[:, None]
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return emb.sum() * 0, 0.0
    d_ap = torch.where(pos, d, torch.full_like(d, -1)).amax(1)
    d_an = torch.where(neg, d, torch.full_like(d, 9)).amin(1)
    l = F.relu(d_ap - d_an + margin)[valid]
    return l.mean(), (l > 0).float().mean().item()


def distill_loss(student, teacher, w_rel=1.0):
    """Cosine to the teacher's embedding + match the batch similarity matrix (relational KD)."""
    cos = (1 - (student * teacher).sum(1)).mean()
    rel = F.mse_loss(student @ student.t(), teacher @ teacher.t())
    return cos + w_rel * rel


def contrastive_pairs(emb, labels, is_forgery, margin=0.5):
    """Classic Siamese contrastive loss (SigNet style), used as a baseline."""
    d = 1 - emb @ emb.t()
    same = labels[:, None] == labels[None, :]
    gen = ~is_forgery
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos = same & gen[None, :] & gen[:, None] & ~eye
    neg = ((~same) | (same & (is_forgery[None, :] | is_forgery[:, None]))) & ~eye
    lp = (d[pos] ** 2).mean() if pos.any() else d.sum() * 0
    ln = (F.relu(margin - d[neg]) ** 2).mean() if neg.any() else d.sum() * 0
    return lp + ln
