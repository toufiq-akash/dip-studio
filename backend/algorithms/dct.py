"""
Module 18 - 2-D DCT and block-transform image compression (JPEG-style simulation).

C[k,n] = α(k)·cos((2n+1)kπ / 2N)  with α(0)=√(1/N), α(k>0)=√(2/N)  (orthonormal);   F = C·B·Cᵀ,  B = Cᵀ·F·C.
The compression pipeline: level shift (−128) → block DCT → divide by quantisation matrix and round → multiply back → inverse DCT.
Entropy figures are an *estimate*; no Huffman/run-length coding or file container is produced.
"""
import cv2
import numpy as np

from ..registry import ParamError, Result, operation, p_bool, p_int, p_select
from ..services import plotting
from ..utils.imaging import clip_uint8, fmt_psnr, mse_psnr, normalize_uint8, to_gray

JPEG_LUMA = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                      [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92], [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], float)
JPEG_CHROMA = np.full((8, 8), 99.0)
JPEG_CHROMA[:4, :4] = [[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]


def dct_matrix(n: int) -> np.ndarray:
    k, i = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    c = np.sqrt(2.0 / n) * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    c[0, :] = np.sqrt(1.0 / n)
    return c


def block_dct(blocks: np.ndarray, C: np.ndarray) -> np.ndarray:
    return C @ blocks @ C.T


def block_idct(coef: np.ndarray, C: np.ndarray) -> np.ndarray:
    return C.T @ coef @ C


def zigzag_order(n: int):
    return sorted(((i, j) for i in range(n) for j in range(n)), key=lambda t: (t[0] + t[1], t[0] if (t[0] + t[1]) % 2 else -t[0]))


def scaled_qtable(base: np.ndarray, quality: int, n: int) -> np.ndarray:
    """JPEG quality scaling; tables for N ≠ 8 are the 8×8 table resized bilinearly."""
    if n != 8:
        base = cv2.resize(base, (n, n), interpolation=cv2.INTER_LINEAR)
    q = max(1, min(100, quality))
    s = 5000.0 / q if q < 50 else 200.0 - 2 * q
    return np.clip(np.floor((base * s + 50) / 100), 1, 255)


def to_blocks(ch: np.ndarray, n: int):
    h, w = ch.shape
    a = np.pad(ch.astype(np.float64), ((0, (-h) % n), (0, (-w) % n)), mode="edge")
    return a.reshape(a.shape[0] // n, n, a.shape[1] // n, n).transpose(0, 2, 1, 3), a.shape


def from_blocks(b: np.ndarray, shape, h, w):
    return b.transpose(0, 2, 1, 3).reshape(shape)[:h, :w]


def entropy_of(values: np.ndarray) -> float:
    _, c = np.unique(values, return_counts=True)
    pr = c / c.sum()
    return float(-(pr * np.log2(pr)).sum())


def basis_images(n: int, shown: int):
    C = dct_matrix(n)
    tile = 12
    canvas = np.full((shown * (tile + 1), shown * (tile + 1)), 128, np.uint8)
    for u in range(shown):
        for v in range(shown):
            b = np.outer(C[u], C[v])
            b = cv2.resize(normalize_uint8(b), (tile, tile), interpolation=cv2.INTER_NEAREST)
            canvas[u * (tile + 1):u * (tile + 1) + tile, v * (tile + 1):v * (tile + 1) + tile] = b
    return cv2.resize(canvas, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)


@operation(
    id="dct_compress", category="transforms", title="DCT & lossy compression simulation",
    params=[p_select("block", "Block size N × N", "8", [("4", "4 × 4"), ("8", "8 × 8 (JPEG)"), ("16", "16 × 16"), ("32", "32 × 32")]),
            p_bool("quantize", "Apply quantisation (untick = lossless DCT round trip)", True),
            p_int("quality", "Quality 1–100 (lower = stronger quantisation)", 30, 1, 100),
            p_select("table", "Quantisation matrix", "jpeg", [("jpeg", "JPEG standard table (scaled by quality)"), ("flat", "Flat: same step for all coefficients")]),
            p_int("flat_step", "Flat step size", 16, 1, 255)],
    info={"summary": "The Discrete Cosine Transform rewrites each block as a sum of cosine patterns. For natural images almost all energy lands in a few low-frequency coefficients (top-left of each block) — this is energy compaction. Compression divides every coefficient by an entry of the quantisation matrix and rounds, which turns most high-frequency coefficients into zeros; the inverse DCT then rebuilds an approximation. Stronger quantisation = smaller size, more distortion. Colour images use YCrCb with the JPEG luminance table for Y and the chrominance table for Cr/Cb (no chroma subsampling).",
          "formula": "F(u,v) = α(u)α(v) ΣₓΣᵧ f(x,y) cos[(2x+1)uπ/2N] cos[(2y+1)vπ/2N]\nQuantise: F_q = round(F / Q)     Reconstruct: F̂ = F_q · Q     f̂ = IDCT(F̂)",
          "inputs": "Block size, quality, quantisation table", "outputs": "Reconstructed image, coefficient maps, quantisation matrix, energy-compaction curve, DCT basis, PSNR, entropy estimate"})
def dct_compress(img, p, ctx):
    n = int(p["block"])
    C = dct_matrix(n)
    zz = zigzag_order(n)
    q_luma = scaled_qtable(JPEG_LUMA, p["quality"], n) if p["table"] == "jpeg" else np.full((n, n), float(p["flat_step"]))
    q_chroma = scaled_qtable(JPEG_CHROMA, p["quality"], n) if p["table"] == "jpeg" else q_luma
    src = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    chans = [src] if img.ndim == 2 else [np.ascontiguousarray(src[:, :, c]) for c in range(3)]
    recs, first = [], None
    for ci, ch in enumerate(chans):
        blocks, shape = to_blocks(ch, n)
        coef = block_dct(blocks - 128.0, C)
        Q = q_luma if ci == 0 else q_chroma
        qcoef = np.round(coef / Q) if p["quantize"] else coef
        deq = qcoef * Q if p["quantize"] else qcoef
        rec = from_blocks(block_idct(deq, C) + 128.0, shape, *ch.shape)
        recs.append(rec)
        if ci == 0:
            first = (coef, qcoef, shape, ch.shape)
    if img.ndim == 2:
        out = clip_uint8(recs[0])
    else:
        out = cv2.cvtColor(clip_uint8(np.dstack(recs)), cv2.COLOR_YCrCb2RGB)
    coef, qcoef, shape, hw = first
    energy = (coef ** 2).mean(axis=(0, 1))
    zz_energy = np.array([energy[i, j] for i, j in zz])
    cum = np.cumsum(zz_energy) / max(zz_energy.sum(), 1e-12)
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    k99 = int(np.searchsorted(cum, 0.99) + 1)
    mse, ps = mse_psnr(img, out)
    ent = entropy_of(qcoef.astype(np.int64)) if p["quantize"] else None
    zeros = float((qcoef == 0).mean() * 100) if p["quantize"] else 0.0
    diff = np.abs(img.astype(int) - out.astype(int))
    diff = diff.mean(axis=2) if diff.ndim == 3 else diff
    panels = [{"title": "DCT coefficients |F| (log scale, block layout)", "image": normalize_uint8(np.log1p(np.abs(from_blocks(coef, shape, *hw))))},
              {"title": "Energy compaction: cumulative energy vs number of coefficients (zig-zag order)", "image": plotting.line_chart({"cumulative energy": cum}, "Energy compaction", "Number of coefficients kept (zig-zag)", "Fraction of energy", ylim=(0, 1.02))}]
    if p["quantize"]:
        panels.insert(1, {"title": "Quantised coefficients (zeros are black)", "image": normalize_uint8(np.log1p(np.abs(from_blocks(qcoef, shape, *hw))))})
        panels.append({"title": "Quantisation matrix Q (brighter = coarser)", "image": cv2.resize(normalize_uint8(q_luma), None, fx=max(1, 160 // n), fy=max(1, 160 // n), interpolation=cv2.INTER_NEAREST)})
    panels.append({"title": f"DCT basis functions (first {min(n, 8)}×{min(n, 8)} of {n}×{n})", "image": basis_images(n, min(n, 8))})
    panels.append({"title": "Absolute error (×5)", "image": clip_uint8(diff * 5)})
    metrics = {"Block": f"{n}×{n}", "MSE": round(mse, 3), "PSNR": fmt_psnr(ps), f"Coefficients for 90 % / 99 % of the energy (of {n * n})": f"{k90} / {k99}"}
    if p["quantize"]:
        metrics.update({"Zero coefficients after quantisation (luma)": f"{zeros:.1f} %", "Entropy of quantised coefficients": f"{ent:.3f} bits/coefficient",
                        "Estimated compression ratio (8 / entropy; indicative only)": f"{8 / max(ent, 1e-6):.1f} : 1"})
    else:
        metrics["Max |error| before rounding (luma)"] = f"{float(np.abs(recs[0] - chans[0]).max()):.2e}"
    tables = []
    if p["quantize"]:
        tables.append({"title": "Quantisation matrix Q (luminance)", "columns": [str(i) for i in range(n)], "rows": [[int(v) for v in row] for row in q_luma[:16, :16]]})
    return Result(image=out, panels=panels, tables=tables, metrics=metrics, label=f"DCT {n}x{n}" + (f" q={p['quality']}" if p["quantize"] else " lossless"))
