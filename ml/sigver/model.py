"""Embedding network: pretrained timm backbone + 256-d L2-normalized head."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# Pixel normalization lives inside the model so the app only feeds 0..1 values.
GRAY_MEAN, GRAY_STD = 0.449, 0.226

PRESETS = {
    "teacher": "convnext_tiny.fb_in22k",
    "student": "mobilenetv4_conv_medium.e500_r256_in1k",
    "student_v3": "mobilenetv3_large_100.ra_in1k",
    "small": "mobilenetv3_small_100.lamb_in1k",
}


class SigEmbedder(nn.Module):
    def __init__(self, backbone: str, emb_dim: int = 256, pretrained: bool = True, drop: float = 0.1):
        super().__init__()
        name = PRESETS.get(backbone, backbone)
        self.backbone_name = name
        self.backbone = timm.create_model(name, pretrained=pretrained, in_chans=1, num_classes=0, global_pool="avg")
        with torch.no_grad():  # real output size (MobileNetV4 has an extra head conv after pooling)
            self.backbone.eval()
            feat = self.backbone(torch.zeros(1, 1, 64, 128)).shape[1]
            self.backbone.train()
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(feat, emb_dim, bias=False), nn.BatchNorm1d(emb_dim))
        self.emb_dim = emb_dim
        # fp16 autocast gives NaN with the MobileNets on Turing GPUs (T4, T2000); ConvNeXt is fine
        self.amp_ok = name.startswith("convnext")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, H, W) float in 0..1. Returns (B, emb_dim) unit vectors."""
        x = (x - GRAY_MEAN) / GRAY_STD
        return F.normalize(self.head(self.backbone(x)), dim=1)

    def param_groups(self, lr: float, backbone_mult: float = 0.1, wd: float = 0.05):
        return [
            {"params": self.backbone.parameters(), "lr": lr * backbone_mult, "weight_decay": wd},
            {"params": self.head.parameters(), "lr": lr, "weight_decay": wd},
        ]


def load_embedder(path, map_location="cpu") -> SigEmbedder:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = SigEmbedder(ck["backbone"], ck["emb_dim"], pretrained=False)
    m.load_state_dict(ck["model"])
    return m.eval()
