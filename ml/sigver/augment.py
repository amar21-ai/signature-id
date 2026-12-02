"""Training augmentation and scan -> phone photo simulation.

All functions work on an "ink crop": uint8, background 0, ink bright
(what preprocess.crop_to_ink returns), and take a numpy Generator.
"""
import cv2
import numpy as np

from . import preprocess as P


# ---------------------------------------------------------------- signer variation

def affine(ink, rng, rot=8.0, scale=(0.85, 1.15), aspect=(0.9, 1.1), shear=0.15):
    h, w = ink.shape
    a = np.deg2rad(rng.uniform(-rot, rot))
    s = rng.uniform(*scale)
    r = rng.uniform(*aspect)
    sh = rng.uniform(-shear, shear)
    sx, sy = s * np.sqrt(r), s / np.sqrt(r)
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[1, sh], [0, 1]]) @ np.diag([sx, sy])
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float64) @ M.T
    mn, mx = corners.min(0), corners.max(0)
    A = np.hstack([M, -mn[:, None]])
    ow, oh = int(np.ceil(mx[0] - mn[0])), int(np.ceil(mx[1] - mn[1]))
    return cv2.warpAffine(ink, A, (max(ow, 1), max(oh, 1)), flags=cv2.INTER_LINEAR, borderValue=0)


def _smooth_field(rng, h, w, sigma):
    """Smooth random field in [-1, 1]: blur a small random grid, then upscale (fast, same look)."""
    step = max(1.0, sigma / 4)
    gh, gw = max(2, int(np.ceil(h / step)) + 1), max(2, int(np.ceil(w / step)) + 1)
    f = cv2.GaussianBlur(rng.uniform(-1, 1, (gh, gw)).astype(np.float32), (0, 0), sigma / step)
    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
    return f / (np.abs(f).max() + 1e-6)


def elastic(ink, rng, alpha=None, sigma=None):
    """Smooth random displacement: imitates how the same person never signs twice the same."""
    h, w = ink.shape
    size = max(h, w)
    alpha = alpha if alpha is not None else rng.uniform(0.01, 0.03) * size
    sigma = sigma if sigma is not None else rng.uniform(0.06, 0.12) * size
    dx = _smooth_field(rng, h, w, sigma) * alpha
    dy = _smooth_field(rng, h, w, sigma) * alpha
    gx = np.arange(w, dtype=np.float32)[None, :] + dx
    gy = np.arange(h, dtype=np.float32)[:, None] + dy
    return cv2.remap(ink, gx, gy, cv2.INTER_LINEAR, borderValue=0)


def stroke_width(ink, rng):
    """Different pens: thicker or thinner strokes (relative to image size)."""
    k = max(2, round(max(ink.shape) / 200))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if rng.random() < 0.5:
        return cv2.dilate(ink, kernel)
    out = cv2.erode(ink, kernel)
    return out if (out > 0).sum() > 0.5 * (ink > 0).sum() else ink


def ink_gamma(ink, rng):
    g = rng.uniform(0.6, 1.5)
    lut = (255.0 * (np.arange(256) / 255.0) ** g).astype(np.uint8)
    lut[0] = 0
    return lut[ink]


def signer_variation(ink, rng, strength=1.0):
    if rng.random() < 0.8 * strength:
        ink = elastic(ink, rng)
    if rng.random() < 0.9:
        ink = affine(ink, rng, rot=8 * strength, shear=0.15 * strength)
    if rng.random() < 0.4:
        ink = stroke_width(ink, rng)
    if rng.random() < 0.4:
        ink = ink_gamma(ink, rng)
    return ink


# ---------------------------------------------------------------- camera simulation

def _low_freq(rng, h, w, cells=4):
    small = rng.uniform(-1, 1, (cells, cells)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def render_photo(ink, rng):
    """Paste ink on simulated paper and add camera effects. Returns a gray 'photo'."""
    # long side of the signature in the photo: 200-560 px (doc scanner output at different
    # distances; scaling by the long side also keeps odd tall/narrow crops small)
    f = rng.uniform(200, 560) / max(ink.shape)
    ink = cv2.resize(ink, (max(1, round(ink.shape[1] * f)), max(1, round(ink.shape[0] * f))),
                     interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    h, w = ink.shape
    mt, mb = (rng.uniform(0.15, 0.8, 2) * h).astype(int)
    ml, mr = (rng.uniform(0.1, 0.5, 2) * w).astype(int)
    ink = cv2.copyMakeBorder(ink, mt, mb, ml, mr, cv2.BORDER_CONSTANT, value=0)
    H, W = ink.shape

    paper = rng.uniform(175, 245) + rng.uniform(3, 12) * _low_freq(rng, H, W, cells=rng.integers(3, 8))
    paper += cv2.randn(np.empty((H, W), np.float32), 0, rng.uniform(1, 5))
    alpha = (ink.astype(np.float32) / 255.0) * rng.uniform(0.75, 1.0)
    tone = rng.uniform(10, 90)
    img = paper * (1 - alpha) + tone * alpha

    # lighting gradient and optional soft shadow
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    g = rng.uniform(-1, 1) * xx / W + rng.uniform(-1, 1) * yy / H
    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    light = rng.uniform(0.6, 0.9) + rng.uniform(0.1, 0.4) * g
    if rng.random() < 0.3:
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        r = rng.uniform(0.3, 0.8) * max(H, W)
        shadow = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        light *= 1 - rng.uniform(0.2, 0.45) * shadow
    img = img * light

    # residual perspective (after the document scanner), up to 4% corner jitter
    if rng.random() < 0.7:
        j = rng.uniform(0, 0.04)
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = src + (rng.uniform(-j, j, (4, 2)) * [W, H]).astype(np.float32)
        Mp = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img.astype(np.float32), Mp, (W, H), borderMode=cv2.BORDER_REPLICATE)

    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.4))
    img = img + cv2.randn(np.empty(img.shape, np.float32), 0, rng.uniform(0, 6))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.8:
        q = int(rng.uniform(35, 95))
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return img


# ---------------------------------------------------------------- full training views

def train_view(ink, rng, p_camera=0.5, strength=1.0):
    """Ink crop -> augmented model input (OUT_H x OUT_W uint8)."""
    ink = signer_variation(ink, rng, strength)
    if rng.random() < p_camera:
        try:
            return P.preprocess(render_photo(ink, rng))
        except P.NoInkError:
            pass
    try:
        return P.fit_canvas(P.crop_to_ink(ink))
    except P.NoInkError:
        return P.fit_canvas(ink)


def enrollment_views(ink, rng, n=4):
    """Extra reference views used at enrollment (mild variation, no camera effects)."""
    out = []
    for _ in range(n):
        v = ink
        v = elastic(v, rng, alpha=rng.uniform(0.008, 0.02) * max(v.shape))
        v = affine(v, rng, rot=4, scale=(0.95, 1.05), aspect=(0.95, 1.05), shear=0.06)
        if rng.random() < 0.3:
            v = stroke_width(v, rng)
        try:
            out.append(P.fit_canvas(P.crop_to_ink(v)))
        except P.NoInkError:
            continue
    return out
