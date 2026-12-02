"""
Module 14 - fingerprint enhancement pipeline (an image-processing demonstration, NOT a validated biometric system).

 1. grayscale                         2. Gaussian high-pass filter in the frequency domain (removes illumination variation)
 3. foreground (ROI) mask             4. binarisation of the ridges (Otsu / adaptive / zero)
 5. clean-up (small blobs/holes)      6. thinning to a 1-pixel skeleton (Zhang–Suen)
 7. minutiae by crossing number:      CN = ½ Σ |P(i) − P(i+1)| over the 8 neighbours  → CN=1 ridge ending, CN=3 bifurcation
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from ..registry import Result, operation, p_bool, p_float, p_int, p_select
from ..utils.imaging import clip_uint8, normalize_uint8, to_gray
from .frequency import filter_gray, log_spectrum_image, build_mask

MAX_SIDE = 800
DISCLAIMER = "Demonstration of image-processing steps only — not a validated biometric identification system."


def zhang_suen(mask: np.ndarray) -> np.ndarray:
    """Zhang–Suen thinning (vectorised): returns a boolean 1-pixel-wide skeleton."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4, p5 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:], img[2:, 2:]
            p6, p7, p8, p9 = img[2:, 1:-1], img[2:, :-2], img[1:-1, :-2], img[:-2, :-2]
            c = img[1:-1, 1:-1]
            B = p2.astype(int) + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(int) for i in range(8))
            if step == 0:
                c1, c2 = (p2 * p4 * p6) == 0, (p4 * p6 * p8) == 0
            else:
                c1, c2 = (p2 * p4 * p8) == 0, (p2 * p6 * p8) == 0
            remove = (c == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if remove.any():
                img[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


def crossing_number(skel: np.ndarray) -> np.ndarray:
    P = np.pad(skel.astype(np.int16), 1)
    n = [P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:], P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]]
    return (sum(np.abs(n[i] - n[(i + 1) % 8]) for i in range(8)) // 2) * skel


def find_minutiae(skel, roi=None, margin=0, min_dist=0):
    cn = crossing_number(skel)
    cand = (cn == 1) | (cn == 3)
    if roi is not None and margin > 0:
        cand &= cv2.erode(roi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)).astype(bool)
    ys, xs = np.nonzero(cand)
    pts = sorted(zip(xs.tolist(), ys.tolist()), key=lambda t: (t[1], t[0]))
    kept = []
    for x, y in pts:
        if all((x - a) ** 2 + (y - b) ** 2 >= min_dist ** 2 for a, b, _ in kept):
            kept.append((x, y, "ending" if cn[y, x] == 1 else "bifurcation"))
    return kept


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask
    for value in (True, False):                                       # small blobs, then small holes
        lab, n = ndi.label(mask == value, structure=np.ones((3, 3)))
        if n:
            sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            small = np.isin(lab, np.nonzero(sizes < min_area)[0] + 1)
            mask = np.where(small, not value, mask)
    return mask


@operation(
    id="fingerprint_pipeline", category="fingerprint", title="Fingerprint enhancement & minutiae pipeline",
    params=[p_float("cutoff", "Gaussian high-pass cutoff D₀ (frequency samples)", 6.0, 1.0, 200.0, step=0.5, help="Smaller = removes only very slow lighting changes; larger = also removes ridge detail. Ridges are around size/period ≈ 30–40 cycles for a 320 px print."),
            p_select("ridges", "Ridges are", "dark", [("dark", "Dark on light"), ("bright", "Bright on dark")]),
            p_select("binarize", "Binarisation", "otsu", [("otsu", "Otsu on the enhanced image"), ("adaptive", "Adaptive (local) threshold"), ("zero", "Zero crossing of the high-pass result")]),
            p_bool("roi", "Mask out the blank background (foreground region only)", True), p_int("min_blob", "Remove blobs/holes smaller than (px)", 25, 0, 500),
            p_int("margin", "Ignore minutiae within this distance of the print border (px)", 20, 0, 80), p_int("min_dist", "Merge minutiae closer than (px)", 6, 0, 40),
            p_select("output", "Image to apply", "minutiae", [("minutiae", "Minutiae overlay"), ("skeleton", "Skeleton"), ("binary", "Binary ridges"), ("enhanced", "Enhanced (high-pass)"), ("original", "Input")])],
    info={"summary": "A classic fingerprint pipeline. A Gaussian high-pass filter in the Fourier domain removes slow brightness changes (uneven pressure/lighting) while keeping the ridge pattern; the result is binarised, cleaned, and thinned to one-pixel-wide ridge lines. Minutiae are found on the skeleton with the crossing number: 1 neighbour-transition pair = ridge ending, 3 = bifurcation. Every intermediate stage is shown. This is an image-processing demonstration, not a validated biometric identification system.",
          "formula": "H(u,v) = 1 − exp(−D²(u,v) / 2D₀²)     G = H·F     CN(p) = ½ Σᵢ |P(i) − P(i+1)|  (i = 1…8, cyclic)     CN = 1: ending,  CN = 3: bifurcation",
          "inputs": "High-pass cutoff, ridge polarity, binarisation method, ROI, clean-up sizes, border margin, merge distance", "outputs": "All stages (spectrum, illumination, enhanced, ROI, binary, skeleton, minutiae overlay), minutiae list with counts"})
def fingerprint_pipeline(img, p, ctx):
    g = to_gray(img)
    note = DISCLAIMER
    if max(g.shape) > MAX_SIDE:
        f = MAX_SIDE / max(g.shape)
        g = cv2.resize(g, (round(g.shape[1] * f), round(g.shape[0] * f)), interpolation=cv2.INTER_AREA)
        note += f" The image was reduced to {g.shape[1]}×{g.shape[0]} for thinning speed."
    hp, F, H, G = filter_gray(g, "highpass", "gaussian", p["cutoff"], 2, 0)
    enhanced = normalize_uint8(np.clip(hp, np.percentile(hp, 1), np.percentile(hp, 99)))
    illum = clip_uint8(g.astype(np.float64) - hp)
    # foreground region from local variation of the enhanced image
    sd = np.sqrt(np.maximum(cv2.boxFilter(hp ** 2, -1, (15, 15)) - cv2.boxFilter(hp, -1, (15, 15)) ** 2, 0))
    roi = sd > 0.30 * np.percentile(sd, 90) if p["roi"] else np.ones(g.shape, bool)
    if p["roi"]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        roi = cv2.morphologyEx(roi.astype(np.uint8), cv2.MORPH_CLOSE, k)
        roi = ndi.binary_fill_holes(cv2.morphologyEx(roi, cv2.MORPH_OPEN, k).astype(bool))
        # the print/background boundary produces a strong false "ridge"; keep the ridge search away from it
        roi = cv2.morphologyEx(roi.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))   # drop thin protrusions
        roi = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))).astype(bool)
    ridge_dark = p["ridges"] == "dark"
    if p["binarize"] == "zero":
        ridge = hp < 0 if ridge_dark else hp > 0
    elif p["binarize"] == "adaptive":
        ridge = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV if ridge_dark else cv2.THRESH_BINARY, 17, 3) > 0
    else:
        _, b = cv2.threshold(enhanced, 0, 255, (cv2.THRESH_BINARY_INV if ridge_dark else cv2.THRESH_BINARY) + cv2.THRESH_OTSU)
        ridge = b > 0
    ridge &= roi
    k3 = np.ones((3, 3), np.uint8)
    ridge = cv2.morphologyEx(cv2.morphologyEx(ridge.astype(np.uint8), cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k3).astype(bool)
    ridge = remove_small(ridge, p["min_blob"])
    skel = zhang_suen(ridge)
    minutiae = find_minutiae(skel, roi if p["roi"] else None, p["margin"], p["min_dist"])
    base = cv2.cvtColor((g * 0.55).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    overlay = base.copy()
    overlay[skel] = (255, 255, 255)
    for x, y, t in minutiae:
        if t == "ending":
            cv2.circle(overlay, (x, y), 5, (255, 40, 40), 1)
        else:
            cv2.rectangle(overlay, (x - 5, y - 5), (x + 5, y + 5), (60, 120, 255), 1)
    n_end = sum(1 for m in minutiae if m[2] == "ending")
    n_bif = len(minutiae) - n_end
    out = {"minutiae": overlay, "skeleton": (skel * 255).astype(np.uint8), "binary": (ridge * 255).astype(np.uint8), "enhanced": enhanced, "original": g}[p["output"]]
    ridge_len = int(skel.sum())
    return Result(image=out, message=note,
                  panels=[{"title": "1. Input (grayscale)", "image": g}, {"title": "2. Log spectrum of the input", "image": log_spectrum_image(F)},
                          {"title": "3. Gaussian high-pass mask H(u,v)", "image": clip_uint8(H * 255)}, {"title": "4. Estimated illumination (removed)", "image": illum},
                          {"title": "5. Enhanced = high-pass result", "image": enhanced}, {"title": "6. Foreground region (ROI)", "image": (roi * 255).astype(np.uint8)},
                          {"title": "7. Binary ridges (cleaned)", "image": (ridge * 255).astype(np.uint8)}, {"title": "8. Skeleton (1-pixel ridges)", "image": (skel * 255).astype(np.uint8)},
                          {"title": f"9. Minutiae: {n_end} endings (red circles), {n_bif} bifurcations (blue squares)", "image": overlay}],
                  tables=[{"title": "Minutiae" + (" (first 200)" if len(minutiae) > 200 else ""), "columns": ["#", "Type", "x", "y"], "rows": [[i + 1, t, x, y] for i, (x, y, t) in enumerate(minutiae[:200])]}],
                  metrics={"Ridge endings": n_end, "Bifurcations": n_bif, "Total minutiae": len(minutiae), "Skeleton length (px)": ridge_len, "Ridge pixels before thinning": int(ridge.sum()),
                           "High-pass D₀": p["cutoff"]}, label=f"Fingerprint ({len(minutiae)} minutiae)")
