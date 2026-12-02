"""Shared preprocessing spec.

This file is mirrored step by step in the Android app
(android/app/src/main/java/.../ml/Preprocessor.kt). If you change a step or a
constant here, change it there too and re-run the parity test.

Output of preprocess(): uint8 image OUT_H x OUT_W, background = 0, ink bright.
The model divides by 255 itself, nothing else is needed.
"""
import math

import cv2
import numpy as np

OUT_H, OUT_W = 160, 320
MAX_SIDE = 1024          # downscale big photos so the longest side is at most this
BG_KERNEL = 31           # closing kernel for the background estimate (must be wider than a stroke)
OTSU_MAX = 220           # never accept an Otsu threshold above this (avoids splitting pure paper noise)
MIN_AREA_FRAC = 1e-5     # specks smaller than this fraction of the image area are removed
MAIN_FRAC = 0.02         # components with >= 2% of all ink are "main" strokes
NEAR_FRAC = 0.10         # small components are kept only if near the main strokes' box
INK_PERCENTILE = 0.90    # ink contrast: this percentile of ink values is mapped to 255
CROP_MARGIN = 4          # pixels added around the ink box
LINE_FRAC = 0.25         # straight runs at least this fraction of the image side count as lines
BORDER_FRAC = 0.06       # ...and are removed only if they lie in this outer band (box frames, paper edges)
LONG_LINE_FRAC = 0.85    # perfectly straight runs this long are removed anywhere (box frames inside the image)
LINE_THICK_FRAC = 0.012  # only thin lines are removed (frames are thin, bold pen strokes are not)
LINE_ISOLATION = 1.6     # ...and only isolated ones: ink in a band around the line <= this x line area
RULED_FRAC = 0.8         # ruled paper is detected from thin smooth lines crossing at least 80% of the page
RULED_MIN_LINES = 3      # ...at least this many of them parallel and evenly spaced (signature strokes never are)
RULED_SPACING_TOL = 0.25 # ...even spacing: gap to a neighbour line within 25% of the median gap
RULED_PARALLEL = 0.05    # ...parallel: slope within this of the median slope
RULED_REMOVE_FRAC = 0.5  # once a page is ruled, lines crossing half the page are removed (faint / partly hidden ones)
RULED_GOOD_COLS = 0.6    # a line needs a thin run in at least this fraction of the columns it spans
RULED_WEAK_COVER = 0.2   # once a page is known to be ruled, lines covering only this much are removed too
RULED_MAX_GAP = 0.15     # a line may be hidden (crossed by strokes) for at most this fraction of the width
RULED_SLOPE = 0.1        # max change of the line height per column of gap (about 6 degrees)
RULED_MAX_RESID = 1.5    # ...and must follow a smooth curve (median distance in px)
CLUSTER_FRAC = 0.03      # on ruled pages keep only the biggest group of ink (gap up to this x page size)
EDGE_FRAC = 0.02         # ...ignoring groups that touch the page edge (headers, margins, page border)


def rnd(x: float) -> int:
    """Round half up (same as Kotlin Math.round). Python round() is half-even."""
    return int(math.floor(x + 0.5))


class NoInkError(ValueError):
    pass


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def limit_size(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    s = max(h, w)
    if s > MAX_SIDE:
        f = MAX_SIDE / s
        gray = cv2.resize(gray, (max(1, rnd(w * f)), max(1, rnd(h * f))), interpolation=cv2.INTER_AREA)
    return gray


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by a background estimate. Removes shadows and lighting gradients."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (BG_KERNEL, BG_KERNEL))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    bg = np.maximum(bg, 1)
    return cv2.divide(gray, bg, scale=255)


def ink_mask(norm: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = min(t, OTSU_MAX)
    _, mask = cv2.threshold(blur, t, 255, cv2.THRESH_BINARY_INV)
    return mask


def remove_border_lines(mask: np.ndarray) -> np.ndarray:
    """Remove thin, perfectly straight horizontal/vertical lines that are not part of the signature.

    Removed: straight runs >= LINE_FRAC of the side inside the outer border band (box frames,
    paper/table edges left by the document scanner), and straight runs >= LONG_LINE_FRAC of the
    side anywhere (box frames inside the image). In both cases only lines at most
    LINE_THICK_FRAC of the image size thick and isolated (paper on both sides), so straight
    parts of signature strokes are never touched.
    """
    h, w = mask.shape
    b = max(2, rnd(BORDER_FRAC * min(h, w)))
    max_t = max(4, rnd(LINE_THICK_FRAC * max(h, w)))
    out = np.zeros_like(mask)
    for horizontal in (True, False):
        def run(frac):
            k = (max(15, rnd(frac * w)), 1) if horizontal else (1, max(15, rnd(frac * h)))
            return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))

        lines = run(LINE_FRAC)
        lines[b:h - b, b:w - b] = 0
        lines = cv2.bitwise_or(lines, run(LONG_LINE_FRAC))
        n, lab, st, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        lut = np.zeros(n, np.uint8)
        for i in range(1, n):
            x, y, cw, ch, area = (int(v) for v in st[i])
            if (ch if horizontal else cw) > max_t:
                continue
            if horizontal:  # band of max_t above and below the line
                y0, y1, x0, x1 = max(y - max_t, 0), min(y + ch + max_t, h), x, x + cw
            else:
                y0, y1, x0, x1 = y, y + ch, max(x - max_t, 0), min(x + cw + max_t, w)
            if cv2.countNonZero(mask[y0:y1, x0:x1]) <= LINE_ISOLATION * area:
                lut[i] = 255
        out = cv2.bitwise_or(out, lut[lab])
    out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return cv2.bitwise_and(mask, cv2.bitwise_not(out))


def _line_bands(m: np.ndarray, max_t: int, min_len: float, min_cover: float = RULED_GOOD_COLS):
    """Thin smooth lines running along the rows of m that span >= min_len columns.

    Every column is split into vertical runs of ink. Thin runs (<= max_t) are line points. Points are
    chained from left to right (a chain may jump over gaps where a pen stroke crosses the line).
    Long chains that follow a smooth curve are lines.
    Returns a list of (x0, x1, a, b, c, x_mid, x_scale, half): the line centre at column x is
    a + b*u + c*u*u with u = (x - x_mid) / x_scale, and the line is +-half px thick.
    """
    h, w = m.shape
    max_gap = max(8, rnd(RULED_MAX_GAP * w))
    chains = []          # each: [xs, cs, ts]
    active = []          # indices of chains that can still grow
    for x in range(w):
        col = np.flatnonzero(m[:, x])
        pts = []
        if len(col):
            starts = [0] + [k for k in range(1, len(col)) if col[k] != col[k - 1] + 1]
            ends = starts[1:] + [len(col)]
            for s0, e0 in zip(starts, ends):
                ln = e0 - s0
                if ln <= max_t:
                    pts.append(((int(col[s0]) + int(col[e0 - 1])) / 2.0, ln))
        still = []
        for ci in active:
            if x - chains[ci][0][-1] <= max_gap:
                still.append(ci)
        active = still
        used = set()
        for c, ln in pts:
            best, best_d = -1, 0.0
            for ci in active:
                if ci in used:
                    continue
                gap = x - chains[ci][0][-1]
                d = abs(chains[ci][1][-1] - c)
                if d <= 1.5 + RULED_SLOPE * gap and (best < 0 or d < best_d):
                    best, best_d = ci, d
            if best < 0:
                chains.append([[x], [c], [ln]])
                active.append(len(chains) - 1)
                used.add(len(chains) - 1)
            else:
                chains[best][0].append(x); chains[best][1].append(c); chains[best][2].append(ln)
                used.add(best)
    out = []
    for xs, cs, ts in chains:
        span = xs[-1] - xs[0] + 1
        if span < min_len or len(xs) < min_cover * span:
            continue
        x_mid, x_scale = xs[0] + (span - 1) / 2.0, max(span / 2.0, 1.0)
        # least squares for a + b*u + c*u^2 (plain sequential sums, same as the Kotlin code)
        s = [0.0] * 5
        r = [0.0] * 3
        for x, c in zip(xs, cs):
            u = (x - x_mid) / x_scale
            pw = 1.0
            for k in range(5):
                s[k] += pw
                if k < 3:
                    r[k] += pw * c
                pw *= u
        sol = _solve3([[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]], r)
        if sol is None:
            continue
        a, b, c = sol
        res = []
        for x, cc in zip(xs, cs):
            u = (x - x_mid) / x_scale
            res.append(abs(cc - (a + b * u + c * u * u)))
        res.sort()
        if res[len(res) // 2] > RULED_MAX_RESID:
            continue
        t = sorted(ts)[len(ts) // 2]
        out.append((xs[0], xs[-1] + 1, a, b, c, x_mid, x_scale, t / 2.0 + 1.0))
    return out


def _solve3(m, r):
    """Gaussian elimination with partial pivoting for a 3x3 system (mirrored in Kotlin)."""
    a = [row[:] + [rv] for row, rv in zip(m, r)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda k: abs(a[k][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        for k in range(col + 1, 3):
            f = a[k][col] / a[col][col]
            for j in range(col, 4):
                a[k][j] -= f * a[col][j]
    x = [0.0, 0.0, 0.0]
    for k in (2, 1, 0):
        x[k] = (a[k][3] - sum(a[k][j] * x[j] for j in range(k + 1, 3))) / a[k][k]
    return x


def _erase_bands(m: np.ndarray, bands) -> np.ndarray:
    """Mask of the pixels of m inside the given line bands."""
    h = m.shape[0]
    rm = np.zeros_like(m)
    for x0, x1, a, b, c, x_mid, x_scale, half in bands:
        for x in range(x0, x1):
            u = (x - x_mid) / x_scale
            yc = a + b * u + c * u * u
            lo, hi = max(rnd(yc - half), 0), min(rnd(yc + half), h - 1)
            if lo <= hi:
                rm[lo:hi + 1, x] = m[lo:hi + 1, x]
    return rm


def _is_ruled(bands, w: int, max_t: int) -> bool:
    """True if the long lines look like printed ruling: >= RULED_MIN_LINES parallel, evenly spaced lines."""
    if len(bands) < RULED_MIN_LINES:
        return False
    xc = (w - 1) / 2.0
    lines = []
    for x0, x1, a, b, c, x_mid, x_scale, half in bands:
        u = (xc - x_mid) / x_scale
        lines.append((a + b * u + c * u * u, (b + 2 * c * u) / x_scale))  # height and slope at the image centre
    lines.sort()
    slopes = sorted(sl for _, sl in lines)
    med_slope = slopes[len(slopes) // 2]
    ys = [y for y, sl in lines if abs(sl - med_slope) <= RULED_PARALLEL]
    if len(ys) < RULED_MIN_LINES:
        return False
    gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    g = sorted(gaps)[len(gaps) // 2]
    if g < 2 * max_t:
        return False
    good = 0
    for i in range(len(ys)):
        near = [gaps[j] for j in (i - 1, i) if 0 <= j < len(gaps)]
        if any(abs(d - g) <= RULED_SPACING_TOL * g for d in near):
            good += 1
    return good >= RULED_MIN_LINES


def remove_ruled_lines(mask: np.ndarray):
    """Ruled / lined paper: remove the printed lines (and page margin lines) but keep the strokes crossing them.

    Only runs when at least RULED_MIN_LINES long thin smooth horizontal lines are found, so plain paper and
    the training scans are never changed. Returns (mask, ruled) where ruled tells if the page was ruled.
    """
    h, w = mask.shape
    max_t = max(4, rnd(LINE_THICK_FRAC * max(h, w)))
    if not _is_ruled(_line_bands(mask, max_t, RULED_FRAC * w), w, max_t):
        return mask, False
    # the page is ruled: now also accept faint lines that the threshold broke into dashes
    rm_h = _erase_bands(mask, _line_bands(mask, max_t, RULED_REMOVE_FRAC * w, RULED_WEAK_COVER))
    mt = np.ascontiguousarray(mask.T)
    rm_v = np.ascontiguousarray(_erase_bands(mt, _line_bands(mt, max_t, RULED_REMOVE_FRAC * h, RULED_WEAK_COVER)).T)
    removed = cv2.bitwise_or(rm_h, rm_v)
    left = cv2.bitwise_and(mask, cv2.bitwise_not(removed))
    # strokes that crossed a line: fill the cut where ink continues on both sides
    k = 2 * max_t + 1
    fill_h = cv2.morphologyEx(left, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    fill_v = cv2.morphologyEx(left, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    back = cv2.bitwise_or(cv2.bitwise_and(rm_h, fill_h), cv2.bitwise_and(rm_v, fill_v))
    return cv2.bitwise_or(left, back), True


def main_cluster(mask: np.ndarray) -> np.ndarray:
    """Keep only the signature on a printed page.

    Flat pieces (leftovers of printed lines) are ignored when grouping the ink. The biggest group of
    nearby ink that does not touch the page edge is the signature (headers, margins and page borders
    touch the edge). Flat pieces inside its box (an underline) are added back.
    If every group touches the edge, the biggest one is kept.
    """
    h, w = mask.shape
    max_t = max(4, rnd(LINE_THICK_FRAC * max(h, w)))
    n0, lab0, st0, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    flat_lut = np.zeros(n0, np.uint8)
    for i in range(1, n0):
        if st0[i, cv2.CC_STAT_HEIGHT] <= max_t or st0[i, cv2.CC_STAT_WIDTH] <= max_t:
            flat_lut[i] = 1
    flat = flat_lut[lab0].astype(bool) & (mask > 0)
    base = mask.copy()
    base[flat] = 0
    if cv2.countNonZero(base) == 0:
        return mask
    k = max(3, rnd(CLUSTER_FRAC * max(h, w)))
    grown = cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    counts = np.bincount(lab[base > 0], minlength=n)
    e = max(2, rnd(EDGE_FRAC * min(h, w)))
    best, best_any = -1, -1
    for i in range(1, n):
        if counts[i] == 0:
            continue
        x, y, cw, ch = (int(v) for v in st[i, :4])
        if best_any < 0 or counts[i] > counts[best_any]:
            best_any = i
        inside = x > e and y > e and x + cw < w - e and y + ch < h - e
        if inside and (best < 0 or counts[i] > counts[best]):
            best = i
    if best < 0:
        best = best_any
    x, y, cw, ch = (int(v) for v in st[best, :4])  # box of the grown group (already padded by about k/2)
    out = np.zeros_like(mask)
    out[(lab == best) & (base > 0)] = 255
    for i in range(1, n0):
        if flat_lut[i]:
            fx, fy, fw, fh = (int(v) for v in st0[i, :4])
            if fx >= x and fy >= y and fx + fw <= x + cw and fy + fh <= y + ch:
                out[lab0 == i] = 255
    return out


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Drop specks and stray marks far from the signature."""
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        raise NoInkError("no ink found")
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(4.0, MIN_AREA_FRAC * h * w)
    keep = areas >= min_area
    if not keep.any():
        raise NoInkError("only specks found")
    total = areas[keep].sum()
    main = keep & (areas >= MAIN_FRAC * total)
    if not main.any():  # ink broken into many tiny pieces: treat all kept pieces as the signature
        main = keep
    xs, ys = stats[1:, cv2.CC_STAT_LEFT], stats[1:, cv2.CC_STAT_TOP]
    ws, hs = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
    x0, y0 = xs[main].min(), ys[main].min()
    x1, y1 = (xs + ws)[main].max(), (ys + hs)[main].max()
    pad = NEAR_FRAC * max(x1 - x0, y1 - y0)
    cx, cy = xs + ws / 2.0, ys + hs / 2.0
    near = (cx >= x0 - pad) & (cx <= x1 + pad) & (cy >= y0 - pad) & (cy <= y1 + pad)
    keep = keep & (main | near)
    lut = np.zeros(n, np.uint8)
    lut[1:][keep] = 255
    return lut[labels]


def ink_image(norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Background 0, ink = darkness, contrast-normalized so pens and scanners look alike."""
    ink = (255 - norm)
    ink[mask == 0] = 0
    vals = ink[mask > 0]
    hist = np.bincount(vals, minlength=256)
    cum = np.cumsum(hist)
    p = int(np.searchsorted(cum, INK_PERCENTILE * cum[-1]))
    p = max(p, 1)
    out = np.minimum(ink.astype(np.int32) * 255 // p, 255).astype(np.uint8)
    out[mask == 0] = 0
    return out


def extract_ink(img: np.ndarray) -> np.ndarray:
    """Full-size ink image (not cropped)."""
    gray = limit_size(to_gray(img))
    norm = flatten_illumination(gray)
    mask, ruled = remove_ruled_lines(remove_border_lines(ink_mask(norm)))
    if ruled:
        mask = main_cluster(mask)
    mask = clean_mask(mask)
    return ink_image(norm, mask)


def crop_to_ink(ink: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        raise NoInkError("empty ink image")
    h, w = ink.shape
    x0, x1 = max(xs.min() - CROP_MARGIN, 0), min(xs.max() + 1 + CROP_MARGIN, w)
    y0, y1 = max(ys.min() - CROP_MARGIN, 0), min(ys.max() + 1 + CROP_MARGIN, h)
    return ink[y0:y1, x0:x1]


def fit_canvas(crop: np.ndarray, out_h: int = OUT_H, out_w: int = OUT_W) -> np.ndarray:
    h, w = crop.shape
    f = min(out_w / w, out_h / h)
    nw, nh = max(1, rnd(w * f)), max(1, rnd(h * f))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out_h, out_w), np.uint8)
    x, y = (out_w - nw) // 2, (out_h - nh) // 2
    canvas[y:y + nh, x:x + nw] = small
    return canvas


def preprocess(img: np.ndarray) -> np.ndarray:
    """Photo or scan (BGR or gray uint8) -> OUT_H x OUT_W uint8 model input."""
    return fit_canvas(crop_to_ink(extract_ink(img)))


def load_gray(path) -> np.ndarray:
    data = np.fromfile(str(path), np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read {path}")
    if img.dtype != np.uint8:  # 16-bit tiffs
        img = (img / 257).astype(np.uint8)
    return to_gray(img)
