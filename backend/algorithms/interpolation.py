"""
Module 4 - interpolation & resizing.  Nearest neighbour, bilinear and bicubic are written from scratch
(NumPy) so that the formulas of the slides are visible, and are verified against cv2.resize.

Coordinate conventions (the slides and OpenCV differ, so both are offered):
  opencv        src = (dst + 0.5)·in/out − 0.5   (pixel centres; what cv2.resize does)
  topleft       src = dst·in/out                 (slide example 2×2 → 4×4:  10 15 20 20 / ...)
  align_corners src = dst·(in−1)/(out−1)         (slide example 2×2 → 3×3:  10 15 20 / 20 25 30 / 30 35 40)
Pixels outside the image are replaced by the nearest border pixel (replicate).
"""
import cv2
import numpy as np

from ..registry import ParamError, Result, operation, p_float, p_int, p_select
from ..services import plotting
from ..utils.imaging import clip_uint8, fmt_psnr, mse_psnr

KEYS_A = -0.75                       # the value OpenCV uses for INTER_CUBIC
MAX_OUTPUT_PIXELS = 12_000_000


def cubic_weight(t: np.ndarray, a: float = KEYS_A) -> np.ndarray:
    """Keys cubic convolution kernel W(t)."""
    t = np.abs(t)
    return np.where(t <= 1, (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1,
                    np.where(t < 2, a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a, 0.0))


def source_coords(out_len: int, in_len: int, convention: str) -> np.ndarray:
    d = np.arange(out_len, dtype=np.float64)
    if convention == "topleft":
        return d * in_len / out_len
    if convention == "align_corners":
        return d * (in_len - 1) / (out_len - 1) if out_len > 1 else np.zeros(1)
    return (d + 0.5) * in_len / out_len - 0.5


def axis_taps(out_len: int, in_len: int, method: str, convention: str):
    """Per-axis source indices (n, taps) and weights (n, taps) for separable resampling."""
    src = source_coords(out_len, in_len, convention)
    if method == "nearest":
        if convention == "opencv":
            idx = np.floor(np.arange(out_len) * in_len / out_len)       # cv2.INTER_NEAREST
        else:
            idx = np.floor(src + 0.5)
        return np.clip(idx, 0, in_len - 1).astype(int)[:, None], np.ones((out_len, 1))
    x0 = np.floor(src)
    f = src - x0
    if method == "bilinear":
        idx = np.stack([x0, x0 + 1], axis=1)
        w = np.stack([1 - f, f], axis=1)
    else:
        idx = np.stack([x0 - 1, x0, x0 + 1, x0 + 2], axis=1)
        w = np.stack([cubic_weight(f + 1), cubic_weight(f), cubic_weight(1 - f), cubic_weight(2 - f)], axis=1)
    return np.clip(idx, 0, in_len - 1).astype(int), w


def resize_custom(img: np.ndarray, out_w: int, out_h: int, method: str = "bilinear", convention: str = "opencv") -> np.ndarray:
    h, w = img.shape[:2]
    ix, wx = axis_taps(out_w, w, method, convention)
    iy, wy = axis_taps(out_h, h, method, convention)
    data = img.astype(np.float64)
    if data.ndim == 2:
        data = data[:, :, None]
    tmp = sum(wx[None, :, k, None] * data[:, ix[:, k], :] for k in range(ix.shape[1]))       # horizontal pass
    out = sum(wy[:, k, None, None] * tmp[iy[:, k], :, :] for k in range(iy.shape[1]))        # vertical pass
    out = clip_uint8(out)
    return out[:, :, 0] if img.ndim == 2 else out


# ------------------------------------------------------------------ sampling at arbitrary float coordinates
def sample_points(img: np.ndarray, ys: np.ndarray, xs: np.ndarray, method: str = "bilinear",
                  border: str = "replicate", fill: float = 0.0, chunk: int = 200_000) -> np.ndarray:
    """Value of the image at float coordinates (ys, xs) - used by the geometric transformations."""
    data = img.astype(np.float64)
    if data.ndim == 2:
        data = data[:, :, None]
    h, w, c = data.shape
    shape = ys.shape
    y, x = ys.ravel().astype(np.float64), xs.ravel().astype(np.float64)
    out = np.empty((y.size, c))
    for s in range(0, y.size, chunk):
        yy, xx = y[s:s + chunk], x[s:s + chunk]
        if method == "nearest":
            out[s:s + chunk] = data[np.clip(np.floor(yy + 0.5).astype(int), 0, h - 1), np.clip(np.floor(xx + 0.5).astype(int), 0, w - 1)]
            continue
        x0, y0 = np.floor(xx), np.floor(yy)
        fx, fy = (xx - x0)[:, None], (yy - y0)[:, None]
        x0, y0 = x0.astype(int), y0.astype(int)
        if method == "bilinear":
            acc = 0
            for dy, wy in ((0, 1 - fy), (1, fy)):
                for dx, wx in ((0, 1 - fx), (1, fx)):
                    acc = acc + wy * wx * data[np.clip(y0 + dy, 0, h - 1), np.clip(x0 + dx, 0, w - 1)]
        else:
            wxs = [cubic_weight(fx + 1), cubic_weight(fx), cubic_weight(1 - fx), cubic_weight(2 - fx)]
            wys = [cubic_weight(fy + 1), cubic_weight(fy), cubic_weight(1 - fy), cubic_weight(2 - fy)]
            acc = 0
            for j in range(4):
                for i in range(4):
                    acc = acc + wys[j] * wxs[i] * data[np.clip(y0 + j - 1, 0, h - 1), np.clip(x0 + i - 1, 0, w - 1)]
        out[s:s + chunk] = acc
    if border == "constant":
        inside = (x >= -0.5) & (x <= w - 0.5) & (y >= -0.5) & (y <= h - 0.5)
        out[~inside] = fill
    res = clip_uint8(out).reshape(shape + (c,))
    return res[..., 0] if img.ndim == 2 else res


# ------------------------------------------------------------------ operations
METHODS = [("nearest", "Nearest neighbour"), ("bilinear", "Bilinear"), ("bicubic", "Bicubic")]
CONVENTIONS = [("opencv", "OpenCV (pixel centres, matches cv2.resize)"), ("topleft", "Slide style (top-left aligned, src = dst/scale)"),
               ("align_corners", "Corners aligned (first/last pixel fixed)")]


@operation(
    id="resize", category="interpolation", title="Resize (scale or exact size)",
    params=[p_select("mode", "Specify by", "factor", [("factor", "Scaling factors"), ("size", "Output width × height")]),
            p_float("fx", "Scale X", 2.0, 0.05, 16.0, step=0.05), p_float("fy", "Scale Y", 2.0, 0.05, 16.0, step=0.05),
            p_int("width", "Width (px)", 256, 1, 8000), p_int("height", "Height (px)", 256, 1, 8000),
            p_select("method", "Interpolation", "bilinear", METHODS), p_select("convention", "Coordinate convention", "opencv", CONVENTIONS)],
    info={"summary": "Changes the image size. Each output pixel is mapped back to a (generally fractional) position in the source and its value is estimated from nearby pixels: the single nearest pixel, the 4 surrounding pixels (bilinear), or the 16 surrounding pixels (bicubic).",
          "formula": "Nearest: f(round(x), round(y))\nBilinear: f = (1−a)(1−b)f₀₀ + a(1−b)f₁₀ + (1−a)b f₀₁ + ab f₁₁\nBicubic: f = Σᵢ Σⱼ f(xᵢ,yⱼ)·W(x−xᵢ)·W(y−yⱼ)   (Keys kernel, a = −0.75)",
          "inputs": "Scale factors or output size, method, coordinate convention", "outputs": "Resized image (the workspace image changes size when applied)"})
def resize(img, p, ctx):
    h, w = img.shape[:2]
    nw, nh = (max(1, round(w * p["fx"])), max(1, round(h * p["fy"]))) if p["mode"] == "factor" else (p["width"], p["height"])
    if nw * nh > MAX_OUTPUT_PIXELS:
        raise ParamError(f"Output would be {nw}×{nh} = {nw * nh / 1e6:.1f} MP; the limit is {MAX_OUTPUT_PIXELS // 1_000_000} MP.")
    out = resize_custom(img, nw, nh, p["method"], p["convention"])
    return Result(image=out, metrics={"Input size": f"{w}×{h}", "Output size": f"{nw}×{nh}", "Scale X / Y": f"{nw / w:.3f} / {nh / h:.3f}"},
                  label=f"Resize {nw}×{nh} ({p['method']})")


@operation(
    id="interpolation_compare", category="interpolation", title="Compare interpolation methods", mode="analysis",
    params=[p_int("factor", "Enlargement factor", 8, 2, 16), p_int("size", "Region size (px)", 24, 6, 96),
            p_int("cx", "Region centre x (−1 = image centre)", -1, -1, 100000, pick="x", group="c"),
            p_int("cy", "Region centre y (−1 = image centre)", -1, -1, 100000, pick="y", group="c"),
            p_select("convention", "Coordinate convention", "opencv", CONVENTIONS)],
    info={"summary": "Enlarges the same small region with all three methods side by side so you can see blocky pixels (nearest), smooth but soft results (bilinear) and sharper smooth results (bicubic). Difference maps show where the methods disagree; the worked example evaluates the bilinear formula by hand.",
          "formula": "f(x,y) = (1−a)(1−b)f₀₀ + a(1−b)f₁₀ + (1−a)b f₀₁ + ab f₁₁,   a = x−⌊x⌋,  b = y−⌊y⌋",
          "inputs": "Factor, region size and centre, convention", "outputs": "Three enlargements, three difference maps, PSNR vs OpenCV, worked bilinear example"})
def interpolation_compare(img, p, ctx):
    h, w = img.shape[:2]
    s = min(p["size"], h, w)
    cx = w // 2 if p["cx"] < 0 else p["cx"]
    cy = h // 2 if p["cy"] < 0 else p["cy"]
    x0, y0 = int(np.clip(cx - s // 2, 0, w - s)), int(np.clip(cy - s // 2, 0, h - s))
    crop = np.ascontiguousarray(img[y0:y0 + s, x0:x0 + s])
    ow = s * p["factor"]
    outs = {m: resize_custom(crop, ow, ow, m, p["convention"]) for m, _ in METHODS}
    cv_flags = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}
    panels, metrics = [{"title": f"Region ({s}×{s} at x={x0}, y={y0})", "image": cv2.resize(crop, (ow, ow), interpolation=cv2.INTER_NEAREST)}], {}
    for m, label in METHODS:
        panels.append({"title": label, "image": outs[m]})
        if p["convention"] == "opencv":
            _, ps = mse_psnr(outs[m], cv2.resize(crop, (ow, ow), interpolation=cv_flags[m]))
            metrics[f"{label}: PSNR vs cv2.resize"] = fmt_psnr(ps)
    g = lambda a: a.astype(np.int16) if a.ndim == 2 else a.astype(np.int16).mean(axis=2)
    for a, b in (("nearest", "bilinear"), ("bilinear", "bicubic"), ("nearest", "bicubic")):
        d = np.abs(g(outs[a]) - g(outs[b]))
        panels.append({"title": f"|{a} − {b}|  (mean {d.mean():.2f})", "image": clip_uint8(d * (255 / max(1, d.max())))})
        metrics[f"Mean |{a} − {b}|"] = round(float(d.mean()), 3)
    g0 = crop if crop.ndim == 2 else crop[:, :, 1]
    sx, sy = min(s - 2, s // 2) + 0.5, min(s - 2, s // 2) + 0.5
    ix, iy = int(sx), int(sy)
    a_, b_ = sx - ix, sy - iy
    f00, f10, f01, f11 = (int(g0[iy, ix]), int(g0[iy, ix + 1]), int(g0[iy + 1, ix]), int(g0[iy + 1, ix + 1]))
    val = (1 - a_) * (1 - b_) * f00 + a_ * (1 - b_) * f10 + (1 - a_) * b_ * f01 + a_ * b_ * f11
    table = {"title": f"Worked bilinear example at source position (x={sx}, y={sy}) in the region",
             "columns": ["Quantity", "Value"],
             "rows": [["f₀₀ (x,y)", f00], ["f₁₀ (x+1,y)", f10], ["f₀₁ (x,y+1)", f01], ["f₁₁ (x+1,y+1)", f11], ["a, b", f"{a_}, {b_}"],
                      ["Result", f"{val:.3f}"]]}
    return Result(panels=panels, tables=[table], metrics=metrics)
