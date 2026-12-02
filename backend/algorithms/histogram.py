"""
Module 7 (histogram analysis & statistics) and Module 8 (histogram modification & equalization).

Source scripts adapted: BasicHistEqualization.py (s = (L-1)*CDF, truncated like the slide),
NormalizedHistEqualization.py (round((cdf-cdf_min)/(MN-cdf_min)*(L-1))), HistogramStretching.py,
ImageContrastHist.py (contrast measures, Michelson overflow fixed), Gray-CLAHE.py / Image_Contrast.py (CLAHE),
ImageMatching2.py (pixel similarity). Histogram matching/specification and AHE are written from scratch.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..registry import Result, operation, p_float, p_int, p_select
from ..services import plotting
from ..utils.imaging import (apply_on_luma, apply_per_channel, clip_uint8, entropy_bits, fmt_psnr,
                             mse_psnr, to_gray, to_rgb)

L = 256


def hist256(g: np.ndarray) -> np.ndarray:
    return np.bincount(g.ravel(), minlength=L)


# ------------------------------------------------------------------ statistics
def histogram_statistics(gray: np.ndarray) -> dict:
    """Mean, variance, std, 3rd central moment and skewness computed from the histogram p(i)."""
    p = hist256(gray) / gray.size
    i = np.arange(L, dtype=np.float64)
    mean = float((i * p).sum())
    var = float(((i - mean) ** 2 * p).sum())
    m3 = float(((i - mean) ** 3 * p).sum())
    std = var ** 0.5
    skew = m3 / std ** 3 if std > 1e-12 else 0.0
    return {"mean": mean, "variance": var, "std": std, "m3": m3, "skewness": skew}


def count_modes(hist: np.ndarray) -> int:
    smooth = gaussian_filter1d(hist.astype(np.float64), sigma=3, mode="nearest")
    padded = np.pad(smooth, 1)                              # lets peaks at 0 / 255 be detected
    peaks, _ = find_peaks(padded, prominence=0.05 * padded.max(), distance=15)
    return int(len(peaks))


def classify_histogram(gray: np.ndarray):
    """Rule-based classification with the numbers shown, so nothing is arbitrary."""
    st = histogram_statistics(gray)
    hist = hist256(gray)
    lo, hi = np.percentile(gray, [1, 99])
    modes = count_modes(hist)
    rows = []
    bright = "Dark" if st["mean"] < L / 3 else ("Light" if st["mean"] > 2 * L / 3 else "Medium brightness")
    rows.append(["Brightness", f"mean = {st['mean']:.1f}", "Dark < 85.3  |  Light > 170.7", bright])
    if st["std"] < 0.15 * L:
        contrast = "Low contrast"
    elif st["std"] > 0.25 * L:
        contrast = "High contrast"
    else:
        contrast = "Normal contrast"
    rows.append(["Contrast", f"std = {st['std']:.1f}, 1–99 % range = {lo:.0f}…{hi:.0f}", "Low < 38.4  |  High > 64", contrast])
    shape = "Unimodal" if modes <= 1 else ("Bimodal" if modes == 2 else "Multimodal")
    rows.append(["Modality", f"{modes} significant peak(s)", "peaks of the smoothed histogram, prominence ≥ 5 % of the tallest", shape])
    labels = [r[3] for r in rows]
    return labels, rows, st, modes


def skew_text(s: float) -> str:
    if abs(s) < 0.1:
        return "approximately symmetric"
    return "right-skewed (long tail toward bright values)" if s > 0 else "left-skewed (long tail toward dark values)"


@operation(
    id="histogram_stats", category="histogram", title="Histogram & statistics", mode="analysis",
    info={"summary": "Builds the 256-bin histogram (and R/G/B histograms for colour), then computes mean, variance, standard deviation, third central moment, skewness and the three contrast measures from your lab. The histogram is classified using the printed thresholds.",
          "formula": "p(i)=n_i/MN   μ=Σ i·p(i)   σ²=Σ (i−μ)²p(i)   μ₃=Σ (i−μ)³p(i)   skewness=μ₃/σ³\nSimple contrast=f_max−f_min   Michelson=(f_max−f_min)/(f_max+f_min)   RMS=σ",
          "inputs": "None (uses the current image; colour uses luminance for the numbers)",
          "outputs": "Histograms, statistics, classification table (Dark/Light/Low/High contrast, Unimodal/Bimodal/Multimodal)"})
def histogram_stats(img, p, ctx):
    gray = to_gray(img)
    labels, rows, st, modes = classify_histogram(gray)
    fmax, fmin = int(gray.max()), int(gray.min())
    michelson = (fmax - fmin) / (fmax + fmin) if fmax + fmin > 0 else 0.0     # int arithmetic: no uint8 overflow
    panels = [{"title": "Grayscale histogram (256 bins)", "image": plotting.histogram_chart(gray, "Grayscale histogram")}]
    if img.ndim == 3:
        panels.append({"title": "RGB histograms", "image": plotting.rgb_histogram_chart(img)})
    metrics = {
        "Mean": round(st["mean"], 4), "Variance": round(st["variance"], 4), "Std deviation": round(st["std"], 4),
        "Third central moment": round(st["m3"], 4), "Skewness": f"{st['skewness']:.4f} — {skew_text(st['skewness'])}",
        "Min / Max": f"{fmin} / {fmax}", "Simple contrast (max−min)": fmax - fmin,
        "Michelson contrast": round(michelson, 4), "RMS contrast": round(st["std"], 4),
        "Entropy": f"{entropy_bits(gray):.4f} bits", "Classification": ", ".join(labels),
    }
    return Result(panels=panels, metrics=metrics,
                  tables=[{"title": "Classification (with the numbers used)", "columns": ["Property", "Measured", "Rule", "Result"], "rows": rows}])


# ------------------------------------------------------------------ stretch / shrink / slide
def _before_after(img, out, title):
    return {"title": title, "image": plotting.histogram_compare(to_gray(img), to_gray(out), title)}


@operation(
    id="hist_stretch", category="histogram", title="Histogram stretching",
    params=[p_select("mode", "Channels", "global", [("global", "Global min/max (lab, keeps colours)"),
                                                    ("per_channel", "Each channel separately"), ("luminance", "Luminance only")]),
            p_float("clip", "Ignore darkest/brightest (%)", 0.0, 0.0, 20.0, step=0.5, help="0 = pure min–max as in the lab; >0 = robust percentile stretch")],
    info={"summary": "Linearly spreads the used intensity range [r_min, r_max] over the whole 0–255 range. This is the lab's HistogramStretching.py; it is also α = 255/(r_max−r_min), β = −α·r_min.",
          "formula": "g = (f − r_min)/(r_max − r_min) · 255      α = 255/(r_max−r_min),  β = −α·r_min",
          "inputs": "Channel mode, percentile clip", "outputs": "Stretched image, before/after histograms, r_min, r_max, α, β"})
def hist_stretch(img, p, ctx):
    info = {}

    def stretch(g, lo_hi=None):
        lo, hi = (np.percentile(g, [p["clip"], 100 - p["clip"]]) if lo_hi is None else lo_hi)
        lo, hi = float(lo), float(hi)
        if hi - lo < 1e-9:
            info["flat"] = True
            return g.copy()
        info.update(lo=lo, hi=hi, alpha=255 / (hi - lo), beta=-255 / (hi - lo) * lo)
        return clip_uint8((g.astype(np.float64) - lo) / (hi - lo) * 255)

    if p["mode"] == "per_channel":
        out = apply_per_channel(img, stretch)
    elif p["mode"] == "luminance":
        out = apply_on_luma(img, stretch)
    else:
        lo, hi = np.percentile(img, [p["clip"], 100 - p["clip"]])
        out = np.ascontiguousarray(stretch(img, (lo, hi)))
    if info.get("flat") and "lo" not in info:
        return Result(image=out, message="The image has a single intensity value, so stretching has nothing to do.", label="Stretch (flat image)")
    m = {k: round(info[k], 4) for k in ("lo", "hi", "alpha", "beta") if k in info}
    return Result(image=out, panels=[_before_after(img, out, "Histogram before / after stretching")],
                  metrics={"r_min": m.get("lo"), "r_max": m.get("hi"), "α": m.get("alpha"), "β": m.get("beta")}, label="Histogram stretch")


@operation(
    id="hist_shrink", category="histogram", title="Histogram shrinking",
    params=[p_int("out_min", "New minimum", 50, 0, 254), p_int("out_max", "New maximum", 200, 1, 255)],
    info={"summary": "The opposite of stretching: squeezes the used range into a narrower band [g_min, g_max]. Reduces contrast.",
          "formula": "g = (g_max − g_min)/(r_max − r_min) · (f − r_min) + g_min",
          "inputs": "New minimum and maximum", "outputs": "Shrunk image, before/after histograms"})
def hist_shrink(img, p, ctx):
    if p["out_max"] <= p["out_min"]:
        from ..registry import ParamError
        raise ParamError("New maximum must be larger than new minimum.")
    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-9:
        out = np.full_like(img, p["out_min"])
    else:
        out = clip_uint8((img.astype(np.float64) - lo) / (hi - lo) * (p["out_max"] - p["out_min"]) + p["out_min"])
    return Result(image=out, panels=[_before_after(img, out, "Histogram before / after shrinking")],
                  metrics={"Input range": f"{int(lo)}–{int(hi)}", "Output range": f"{int(out.min())}–{int(out.max())}"}, label="Histogram shrink")


@operation(
    id="hist_slide", category="histogram", title="Histogram sliding",
    params=[p_int("offset", "Offset (+ brighter, − darker)", 40, -255, 255)],
    info={"summary": "Adds a constant to every pixel, which slides the whole histogram left or right without changing its shape. Values that leave 0–255 are clipped (pile up at the ends).",
          "formula": "g = clip(f + offset, 0, 255)", "inputs": "Offset", "outputs": "Shifted image, before/after histograms"})
def hist_slide(img, p, ctx):
    out = clip_uint8(img.astype(np.int32) + p["offset"])
    clipped = float(((img.astype(np.int32) + p["offset"] < 0) | (img.astype(np.int32) + p["offset"] > 255)).mean() * 100)
    return Result(image=out, panels=[_before_after(img, out, "Histogram before / after sliding")],
                  metrics={"Offset": p["offset"], "Pixels clipped": f"{clipped:.2f} %"}, label=f"Histogram slide {p['offset']:+d}")


# ------------------------------------------------------------------ global equalization
def equalize_lut(hist: np.ndarray, variant: str = "normalized") -> np.ndarray:
    """Intensity mapping for global histogram equalization (the two variants from the lab slides)."""
    n = int(hist.sum())
    cdf = np.cumsum(hist)
    if variant == "basic":                               # BasicHistEqualization.py: s=(L-1)·CDF, truncated by int()
        lut = np.floor((L - 1) * cdf / n)
    else:                                                # NormalizedHistEqualization.py
        cdf_min = int(cdf[cdf > 0][0])
        if n == cdf_min:                                 # constant image
            return np.arange(L, dtype=np.uint8)
        lut = np.round((cdf - cdf_min) / (n - cdf_min) * (L - 1))
    return np.clip(lut, 0, 255).astype(np.uint8)


@operation(
    id="hist_equalize", category="histogram", title="Histogram equalization (global)",
    params=[p_select("variant", "Formula", "normalized", [("normalized", "Normalized: round((cdf−cdf_min)/(MN−cdf_min)·255)"),
                                                          ("basic", "Basic (lab slide): floor(255·cdf)")]),
            p_select("color", "Colour images", "luminance", [("luminance", "Equalize luminance only"), ("per_channel", "Each channel separately")])],
    info={"summary": "Remaps intensities so the cumulative distribution becomes roughly linear, spreading the histogram. Both formulas used in your two scripts are available; the normalized one reproduces the slide table (52→0, 55→12, 58→20 … 154→255).",
          "formula": "Normalized: h(v) = round( (cdf(v) − cdf_min)/(M·N − cdf_min) · (L−1) )\nBasic: s(v) = (L−1)·cdf(v)/(M·N)  (truncated)",
          "inputs": "Formula variant, colour handling", "outputs": "Equalized image, histograms, CDF curves, intensity mapping table"})
def hist_equalize(img, p, ctx):
    gray = to_gray(img)
    lut_gray = equalize_lut(hist256(gray), p["variant"])
    fn = lambda g: equalize_lut(hist256(g), p["variant"])[g]
    out = apply_on_luma(img, fn) if p["color"] == "luminance" else apply_per_channel(img, fn)
    h0 = hist256(gray)
    cdf0 = np.cumsum(h0) / gray.size
    og = to_gray(out)
    cdf1 = np.cumsum(hist256(og)) / og.size
    used = np.nonzero(h0)[0]
    rows = [[int(v), int(h0[v]), int(np.cumsum(h0)[v]), f"{cdf0[v]:.4f}", int(lut_gray[v])] for v in used[:64]]
    return Result(
        image=out,
        panels=[_before_after(img, out, "Histogram before / after equalization"),
                {"title": "CDF before vs after", "image": plotting.line_chart({"Original": cdf0, "Equalized": cdf1}, "Cumulative distribution", "Intensity", "CDF", ylim=(0, 1.02))},
                {"title": "Mapping function v → h(v)", "image": plotting.line_chart({"h(v)": lut_gray.astype(float)}, "Intensity mapping", "Input", "Output")}],
        tables=[{"title": "Intensity mapping" + (" (first 64 occurring values)" if len(used) > 64 else ""),
                 "columns": ["v", "count", "cdf(v)", "cdf/MN", "h(v)"], "rows": rows}],
        metrics={"Total pixels MN": gray.size, "cdf_min": int(np.cumsum(h0)[used[0]]), "Entropy before → after": f"{entropy_bits(gray):.3f} → {entropy_bits(og):.3f}"},
        label=f"Equalize ({p['variant']})")


# ------------------------------------------------------------------ AHE / CLAHE
def tiled_equalize(gray: np.ndarray, ty: int, tx: int, clip: float | None = None) -> np.ndarray:
    """
    Adaptive histogram equalization with tile look-up tables blended by bilinear interpolation.
    clip=None -> plain AHE.  clip=c  -> CLAHE: each tile histogram is clipped at c·(tile pixels/256) and the
    removed counts are redistributed evenly before the CDF is built.
    """
    h, w = gray.shape
    ty, tx = max(1, min(ty, h)), max(1, min(tx, w))
    ys = np.linspace(0, h, ty + 1).astype(int)
    xs = np.linspace(0, w, tx + 1).astype(int)
    luts = np.zeros((ty, tx, L), dtype=np.float32)
    for i in range(ty):
        for j in range(tx):
            tile = gray[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            hist = hist256(tile).astype(np.float64)
            n = tile.size
            if clip is not None:
                limit = max(1.0, clip * n / L)
                for _ in range(10):                                  # redistribute clipped counts
                    excess = np.maximum(hist - limit, 0).sum()
                    if excess < 1e-6:
                        break
                    hist = np.minimum(hist, limit) + excess / L
            cdf = np.cumsum(hist)
            nz = cdf[hist > 0]
            cmin = nz[0] if len(nz) else 0
            luts[i, j] = np.clip(np.round((cdf - cmin) / max(cdf[-1] - cmin, 1e-9) * (L - 1)), 0, 255)
    cy = (ys[:-1] + ys[1:]) / 2.0 - 0.5                                # tile centres
    cx = (xs[:-1] + xs[1:]) / 2.0 - 0.5
    yy, xx = np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64)
    iy = np.clip(np.searchsorted(cy, yy, side="right") - 1, 0, ty - 1)
    ix = np.clip(np.searchsorted(cx, xx, side="right") - 1, 0, tx - 1)
    iy2, ix2 = np.clip(iy + 1, 0, ty - 1), np.clip(ix + 1, 0, tx - 1)
    wy = np.where(iy2 > iy, (yy - cy[iy]) / np.maximum(cy[iy2] - cy[iy], 1e-9), 0.0).clip(0, 1)
    wx = np.where(ix2 > ix, (xx - cx[ix]) / np.maximum(cx[ix2] - cx[ix], 1e-9), 0.0).clip(0, 1)
    wy, wx = wy[:, None].astype(np.float32), wx[None, :].astype(np.float32)
    g = gray
    out = ((1 - wy) * (1 - wx) * luts[iy[:, None], ix[None, :], g] + (1 - wy) * wx * luts[iy[:, None], ix2[None, :], g]
           + wy * (1 - wx) * luts[iy2[:, None], ix[None, :], g] + wy * wx * luts[iy2[:, None], ix2[None, :], g])
    return clip_uint8(out)


@operation(
    id="ahe", category="histogram", title="Adaptive histogram equalization (AHE)",
    params=[p_int("tiles_y", "Tile rows", 8, 1, 32), p_int("tiles_x", "Tile columns", 8, 1, 32)],
    info={"summary": "Equalizes each tile of the image with its own histogram and blends neighbouring tile mappings by bilinear interpolation, so local contrast improves. Without a clip limit it can over-amplify noise in flat areas (CLAHE fixes that).",
          "formula": "g(x,y) = bilinear blend of  h_tile(f(x,y))  from the 4 nearest tile centres",
          "inputs": "Tile grid", "outputs": "Locally equalized image, before/after histograms"})
def ahe(img, p, ctx):
    out = apply_on_luma(img, lambda g: tiled_equalize(g, p["tiles_y"], p["tiles_x"], None))
    return Result(image=out, panels=[_before_after(img, out, "Histogram before / after AHE")],
                  metrics={"Tiles": f"{p['tiles_y']} × {p['tiles_x']}"}, label=f"AHE {p['tiles_y']}x{p['tiles_x']}")


@operation(
    id="clahe", category="histogram", title="CLAHE (contrast-limited AHE)",
    params=[p_float("clip", "Clip limit", 2.0, 1.0, 40.0, step=0.5), p_int("tiles", "Tile grid (n × n)", 8, 1, 32),
            p_select("engine", "Engine", "opencv", [("opencv", "OpenCV createCLAHE (as in the lab)"), ("custom", "Own implementation")])],
    info={"summary": "AHE with a limit on how tall a tile histogram bar may become. Clipped counts are redistributed, which stops noise from being over-amplified. Your lab used clipLimit 2.0 (Gray-CLAHE.py) and 20.0 (Image_Contrast.py) with 8×8 tiles.",
          "formula": "clip each tile histogram at  clip·(pixels in tile)/256,  redistribute the excess evenly, equalize, interpolate",
          "inputs": "Clip limit, tile grid, engine", "outputs": "CLAHE image, before/after histograms"})
def clahe(img, p, ctx):
    if p["engine"] == "opencv":
        c = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=(p["tiles"], p["tiles"]))
        fn = lambda g: c.apply(g)
    else:
        fn = lambda g: tiled_equalize(g, p["tiles"], p["tiles"], p["clip"])
    out = apply_on_luma(img, fn)
    return Result(image=out, panels=[_before_after(img, out, "Histogram before / after CLAHE")],
                  metrics={"Clip limit": p["clip"], "Tile grid": f"{p['tiles']}×{p['tiles']}", "Engine": p["engine"]}, label=f"CLAHE clip={p['clip']:g}")


# ------------------------------------------------------------------ histogram matching
def match_histogram(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Histogram specification: map src so its CDF follows the CDF of ref (both 2-D uint8)."""
    s_cdf = np.cumsum(hist256(src)) / src.size
    r_cdf = np.cumsum(hist256(ref)) / ref.size
    lut = np.clip(np.searchsorted(r_cdf, s_cdf, side="left"), 0, 255).astype(np.uint8)
    return lut[src]


@operation(
    id="hist_match", category="histogram", title="Histogram matching (specification)", needs_reference=True,
    params=[p_select("color", "Colour images", "per_channel", [("per_channel", "Match each channel"), ("luminance", "Match luminance only")])],
    info={"summary": "Changes the source image so its histogram follows the histogram of a second, reference image. For every source level the level of the reference with the closest cumulative probability is used. Upload the reference with the button on this tool.",
          "formula": "z = G⁻¹( T(r) ),   T(r)=CDF_source(r),  G = CDF_reference",
          "inputs": "Reference image (upload), colour handling", "outputs": "Matched image, three histograms, CDF curves"})
def hist_match(img, p, ctx):
    ref = ctx.reference
    if img.ndim == 3 and ref.ndim == 3 and p["color"] == "per_channel":
        out = np.dstack([match_histogram(np.ascontiguousarray(img[:, :, i]), np.ascontiguousarray(ref[:, :, i])) for i in range(3)])
    else:
        ref_g = to_gray(ref)
        out = apply_on_luma(img, lambda g: match_histogram(g, ref_g))
    sg, rg, og = to_gray(img), to_gray(ref), to_gray(out)
    cdfs = {k: np.cumsum(hist256(g)) / g.size for k, g in (("Source", sg), ("Reference", rg), ("Matched", og))}
    fig = plotting.line_chart(cdfs, "CDFs: matched should follow the reference", "Intensity", "CDF", ylim=(0, 1.02))
    hist_fig = plotting.histogram_compare(rg, og, "Reference vs matched", ("Reference", "Matched"))
    gap0 = float(np.abs(cdfs["Source"] - cdfs["Reference"]).mean())
    gap1 = float(np.abs(cdfs["Matched"] - cdfs["Reference"]).mean())
    return Result(image=out,
                  panels=[{"title": "Source vs matched histogram", "image": plotting.histogram_compare(sg, og, "Source vs matched", ("Source", "Matched"))},
                          {"title": "Reference vs matched histogram", "image": hist_fig},
                          {"title": "CDF comparison", "image": fig}, {"title": "Reference image", "image": ref}],
                  metrics={"Mean |CDF gap| before": round(gap0, 5), "Mean |CDF gap| after": round(gap1, 5)}, label="Histogram matching")


@operation(
    id="image_similarity", category="histogram", title="Pixel similarity (lab ImageMatching2)", needs_reference=True,
    params=[p_int("tolerance", "Tolerance", 5, 0, 255)],
    info={"summary": "The comparison done by your ImageMatching2.py: the reference is resized to the source size and a pixel counts as similar when the absolute grayscale difference is within the tolerance. (Int16 arithmetic avoids uint8 wrap-around.) This is NOT histogram specification — use the tool above for that.",
          "formula": "similar(x,y) = |f(x,y) − r(x,y)| ≤ T      similarity % = similar pixels / total · 100",
          "inputs": "Reference image, tolerance", "outputs": "Similarity mask (white = similar), difference map, counts"})
def image_similarity(img, p, ctx):
    src = to_gray(img)
    ref = cv2.resize(to_gray(ctx.reference), (src.shape[1], src.shape[0]))
    diff = np.abs(src.astype(np.int16) - ref.astype(np.int16))
    similar = diff <= p["tolerance"]
    n = int(similar.sum())
    mask = (similar * 255).astype(np.uint8)
    return Result(image=mask, panels=[{"title": "Absolute difference", "image": clip_uint8(diff)}, {"title": "Resized reference", "image": ref}],
                  metrics={"Similar pixels": n, "Different pixels": int(similar.size - n), "Total pixels": int(similar.size),
                           "Tolerance": p["tolerance"], "Similarity": f"{n / similar.size * 100:.3f} %"}, label=f"Similarity mask T={p['tolerance']}")
