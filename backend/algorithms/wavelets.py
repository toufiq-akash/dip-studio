"""
Module 13 - Haar wavelet transform (1-D and 2-D, multi-level, with exact reconstruction). Written from scratch.

Orthonormal Haar:  approximation a = (x₀ + x₁)/√2,  detail d = (x₀ − x₁)/√2   (energy is preserved: Parseval).
2-D sub-bands:  LL = low-pass both ways,  HL = high-pass horizontally (vertical edges),
                LH = high-pass vertically (horizontal edges),  HH = diagonal detail.
Odd sizes are padded by repeating the last row/column and cropped again on reconstruction.
"""
import numpy as np

from ..registry import ParamError, Result, operation, p_float, p_int, p_select
from ..services import plotting
from ..utils.imaging import clip_uint8, fmt_psnr, mse_psnr, normalize_uint8, to_gray

S2 = np.sqrt(2.0)


def haar_step(x: np.ndarray, axis: int):
    x = np.moveaxis(x, axis, 0)
    a, d = (x[0::2] + x[1::2]) / S2, (x[0::2] - x[1::2]) / S2
    return np.moveaxis(a, 0, axis), np.moveaxis(d, 0, axis)


def haar_unstep(a: np.ndarray, d: np.ndarray, axis: int):
    a, d = np.moveaxis(a, axis, 0), np.moveaxis(d, axis, 0)
    out = np.empty((a.shape[0] * 2,) + a.shape[1:])
    out[0::2], out[1::2] = (a + d) / S2, (a - d) / S2
    return np.moveaxis(out, 0, axis)


def pad_even(a: np.ndarray) -> np.ndarray:
    if a.shape[0] % 2:
        a = np.concatenate([a, a[-1:]], axis=0)
    if a.ndim > 1 and a.shape[1] % 2:
        a = np.concatenate([a, a[:, -1:]], axis=1)
    return a


def dwt2(a: np.ndarray):
    low, high = haar_step(a, 1)                       # horizontal pass
    LL, LH = haar_step(low, 0)                        # vertical pass on the low half
    HL, HH = haar_step(high, 0)                       # vertical pass on the high half
    return LL, LH, HL, HH


def idwt2(LL, LH, HL, HH):
    return haar_unstep(haar_unstep(LL, LH, 0), haar_unstep(HL, HH, 0), 1)


def wavedec2(a: np.ndarray, levels: int):
    approx, details, shapes = a.astype(np.float64), [], []
    for _ in range(levels):
        shapes.append(approx.shape)
        approx, *bands = dwt2(pad_even(approx))
        details.append(tuple(bands))
    return approx, details, shapes


def waverec2(approx, details, shapes):
    a = approx
    for bands, shp in zip(reversed(details), reversed(shapes)):
        a = idwt2(a, *bands)[:shp[0], :shp[1]]
    return a


def wavedec1(x: np.ndarray, levels: int):
    approx, details, lengths = x.astype(np.float64), [], []
    for _ in range(levels):
        lengths.append(len(approx))
        if len(approx) % 2:
            approx = np.append(approx, approx[-1])
        approx, d = haar_step(approx, 0)
        details.append(d)
    return approx, details, lengths


def waverec1(approx, details, lengths):
    a = approx
    for d, n in zip(reversed(details), reversed(lengths)):
        a = haar_unstep(a, d, 0)[:n]
    return a


def band_image(c: np.ndarray, detail: bool) -> np.ndarray:
    return normalize_uint8(np.abs(c)) if detail else clip_uint8(c)


def pyramid_image(approx, details, levels):
    """Classic tiled layout: LL top-left, HL top-right, LH bottom-left, HH bottom-right, recursing into LL."""
    h1, w1 = details[0][0].shape[0] * 2, details[0][0].shape[1] * 2
    canvas = np.zeros((h1, w1), np.uint8)
    for lvl in range(levels):
        LH, HL, HH = details[lvl]
        bh, bw = LH.shape
        canvas[0:bh, bw:2 * bw] = band_image(HL, True)
        canvas[bh:2 * bh, 0:bw] = band_image(LH, True)
        canvas[bh:2 * bh, bw:2 * bw] = band_image(HH, True)
    ah, aw = approx.shape
    canvas[0:ah, 0:aw] = clip_uint8(approx / 2 ** levels)
    return canvas


def _reconstruct_channel(ch, levels, mode, thr):
    approx, details, shapes = wavedec2(ch, levels)
    if mode == "approx_only":
        details = [tuple(np.zeros_like(b) for b in bands) for bands in details]
    elif mode == "threshold":
        details = [tuple(np.where(np.abs(b) < thr, 0.0, b) for b in bands) for bands in details]
    return waverec2(approx, details, shapes), approx, details


@operation(
    id="haar_2d", category="wavelet", title="2-D Haar wavelet decomposition (levels 1–4)",
    params=[p_int("levels", "Decomposition levels", 2, 1, 4),
            p_select("reconstruct", "Reconstruction", "exact", [("exact", "Exact — use all coefficients"), ("approx_only", "Approximation only (all details = 0)"), ("threshold", "Zero small detail coefficients (compression)")]),
            p_float("threshold", "Detail threshold (|coefficient| below this → 0)", 10.0, 0.0, 255.0, step=1.0),
            p_select("output", "Image to apply", "reconstruction", [("reconstruction", "Reconstructed image"), ("pyramid", "Sub-band pyramid (details scaled for visibility)"), ("approximation", "Final LL approximation")])],
    info={"summary": "Splits the image into a coarse approximation (LL) and three kinds of detail: HL (vertical edges), LH (horizontal edges) and HH (diagonals). The LL band is split again for the next level. Because the Haar transform is orthonormal, the inverse reproduces the image exactly; zeroing small details gives a simple compression, zeroing all details a blurry version.",
          "formula": "a = (x₂ᵢ + x₂ᵢ₊₁)/√2     d = (x₂ᵢ − x₂ᵢ₊₁)/√2     (rows, then columns)     inverse: x₂ᵢ = (a+d)/√2,  x₂ᵢ₊₁ = (a−d)/√2",
          "inputs": "Levels, reconstruction style, threshold, image to apply", "outputs": "LL, LH, HL, HH of every level, pyramid, reconstruction, energy per band, exactness check"})
def haar_2d(img, p, ctx):
    g = to_gray(img)
    L = p["levels"]
    approx, details, shapes = wavedec2(g, L)
    panels, rows, total = [], [], float((g.astype(float) ** 2).sum())
    for lvl in range(L):
        LH, HL, HH = details[lvl]
        ll_here = approx if lvl == L - 1 else None
        for name, b in (("LH", LH), ("HL", HL), ("HH", HH)):
            panels.append({"title": f"Level {lvl + 1} — {name}", "image": band_image(b, True), "caption": "scaled to 0–255 by |coefficient|"})
            rows.append([f"Level {lvl + 1}", name, f"{b.shape[1]}×{b.shape[0]}", f"{float((b ** 2).sum() / total * 100):.3f} %", f"{float((np.abs(b) < 1e-9).mean() * 100):.1f} %"])
        if ll_here is not None:
            panels.append({"title": f"Level {L} — LL (approximation)", "image": clip_uint8(approx / 2 ** L)})
            rows.append([f"Level {L}", "LL", f"{approx.shape[1]}×{approx.shape[0]}", f"{float((approx ** 2).sum() / total * 100):.3f} %", "—"])
    panels.insert(0, {"title": "Sub-band pyramid (LL top-left, HL right, LH below, HH diagonal)", "image": pyramid_image(approx, details, L)})
    chans = [img] if img.ndim == 2 else [np.ascontiguousarray(img[:, :, c]) for c in range(3)]
    recs = [_reconstruct_channel(c, L, p["reconstruct"], p["threshold"])[0] for c in chans]
    rec = recs[0] if img.ndim == 2 else np.dstack(recs)
    rec_u8 = clip_uint8(rec)
    exact_err = float(np.abs(waverec2(approx, details, shapes) - g).max())
    energy_coeffs = float((approx ** 2).sum() + sum((b ** 2).sum() for bands in details for b in bands))
    mse, ps = mse_psnr(img, rec_u8)
    out = {"reconstruction": rec_u8, "pyramid": panels[0]["image"], "approximation": clip_uint8(approx / 2 ** L)}[p["output"]]
    return Result(image=out, panels=panels,
                  tables=[{"title": "Sub-bands and where the energy is", "columns": ["Level", "Band", "Size", "Share of image energy", "Zero coefficients"], "rows": rows}],
                  metrics={"Max |f − inverse(forward(f))| (exact)": f"{exact_err:.2e}", "Parseval Σf² vs Σcoeff²": f"{total:.1f} vs {energy_coeffs:.1f}",
                           "Reconstruction": p["reconstruct"], "PSNR of reconstruction": fmt_psnr(ps)}, label=f"Haar {L} levels ({p['reconstruct']})")


@operation(
    id="haar_1d", category="wavelet", title="1-D Haar wavelet transform", mode="analysis",
    params=[p_select("source", "Signal", "row", [("row", "A row of the image"), ("col", "A column of the image"), ("sines", "Two sines"), ("step", "Step + spike")]),
            p_int("index", "Row / column number", 0, 0, 100000), p_int("n", "Samples", 64, 8, 256), p_int("levels", "Levels", 3, 1, 5)],
    info={"summary": "Pairs of neighbouring samples are replaced by their scaled sum (approximation, half the length) and scaled difference (detail). Repeating on the approximation gives several levels. Smooth parts give tiny details; jumps and spikes give large ones.",
          "formula": "aᵢ = (x₂ᵢ + x₂ᵢ₊₁)/√2     dᵢ = (x₂ᵢ − x₂ᵢ₊₁)/√2", "inputs": "Signal, samples, levels", "outputs": "Approximation and detail coefficients per level, exact reconstruction check"})
def haar_1d(img, p, ctx):
    g = to_gray(img)
    n = p["n"]
    if p["source"] in ("row", "col"):
        lim = g.shape[0] if p["source"] == "row" else g.shape[1]
        if p["index"] >= lim:
            raise ParamError(f"{p['source'].title()} {p['index']} does not exist (the image has {lim}).")
        x = (g[p["index"], :] if p["source"] == "row" else g[:, p["index"]]).astype(float)[:n]
    else:
        t = np.arange(n)
        x = (100 * np.sin(2 * np.pi * 3 * t / n) + 40 * np.sin(2 * np.pi * 17 * t / n)) if p["source"] == "sines" else np.where(t < n // 2, 20.0, 120.0) + np.where(t == n // 4, 80.0, 0.0)
    approx, details, lengths = wavedec1(x, p["levels"])
    rec = waverec1(approx, details, lengths)
    series = {"signal x": x}
    panels = [{"title": "Signal", "image": plotting.line_chart(series, "Input signal", "n", "value")},
              {"title": "Approximation (final level)", "image": plotting.line_chart({"a": approx}, f"Approximation after {p['levels']} level(s)", "i", "value", marker="o")}]
    for i, d in enumerate(details):
        panels.append({"title": f"Detail level {i + 1}", "image": plotting.stem_chart({f"d{i + 1}": d}, f"Detail coefficients, level {i + 1}", "i", "value")})
    rows = [["approx", " ".join(f"{v:.2f}" for v in approx[:8])] + []] + [[f"detail {i + 1}", " ".join(f"{v:.2f}" for v in d[:8])] for i, d in enumerate(details)]
    energy = float((approx ** 2).sum() + sum((d ** 2).sum() for d in details))
    return Result(panels=panels, tables=[{"title": "First coefficients", "columns": ["Band", "Values"], "rows": rows}],
                  metrics={"Samples": len(x), "Max |x − inverse(forward(x))|": f"{np.abs(rec - x).max():.2e}", "Σx² vs Σcoeff²": f"{(x ** 2).sum():.2f} vs {energy:.2f}"})
