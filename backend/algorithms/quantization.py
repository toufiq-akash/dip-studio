"""Module 3 - sampling and quantization (Lab 1 slides: sampling, quantization, ImageResize.py)."""
import cv2
import numpy as np

from ..registry import ParamError, Result, operation, p_bool, p_int, p_select
from ..services import plotting
from ..utils.imaging import clip_uint8, fmt_psnr, mse_psnr, to_gray

L = 256


# ------------------------------------------------------------------ sampling
@operation(
    id="sampling", category="quantization", title="Sampling / downsampling",
    params=[p_int("factor", "Reduction factor n", 4, 1, 64, help="new size = size / n"),
            p_select("method", "Method", "grid", [("grid", "Nearest-neighbour grid (keep every n-th pixel)"),
                                                  ("average", "Area average"), ("bilinear", "OpenCV default resize (bilinear)")]),
            p_bool("restore", "Show enlarged back to the original size (see the blocks)", False)],
    info={"summary": "Sampling reduces the number of pixels. The grid method keeps one pixel out of every n×n block (img[::n, ::n]); averaging uses the mean of each block. Enlarging back with nearest neighbour shows how much spatial detail was lost.",
          "formula": "g(x,y) = f(n·x, n·y)   (grid)      g(x,y) = mean of the n×n block   (area)",
          "inputs": "Factor n, method, restore", "outputs": "Down-sampled image (smaller) or its blocky enlargement"})
def sampling(img, p, ctx):
    n = p["factor"]
    h, w = img.shape[:2]
    nh, nw = max(1, h // n), max(1, w // n)
    if p["method"] == "grid":
        out = np.ascontiguousarray(img[::n, ::n])
    elif p["method"] == "average":
        out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        out = cv2.resize(img, (nw, nh))
    small = out
    if p["restore"]:
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return Result(image=out, metrics={"Original size": f"{w}×{h}", "Sampled size": f"{small.shape[1]}×{small.shape[0]}",
                                      "Pixels kept": f"{small.shape[0] * small.shape[1] / (w * h) * 100:.2f} %"},
                  label=f"Sampling n={n} ({p['method']})")


# ------------------------------------------------------------------ uniform quantization
def quantize_uniform(img: np.ndarray, levels: int) -> np.ndarray:
    """q = floor(f·L/256) (index 0..L-1);  output = round(q·255/(L-1)).  Overflow-safe (float math)."""
    q = np.floor(img.astype(np.float64) * levels / L)
    return clip_uint8(q * 255.0 / (levels - 1))


@operation(
    id="quantize_uniform", category="quantization", title="Uniform quantization",
    params=[p_select("mode", "Target", "3", [("3", "8-bit → 3-bit (8 levels)"), ("2", "8-bit → 2-bit (4 levels)"), ("1", "8-bit → 1-bit (2 levels)"), ("custom", "Custom number of levels")]),
            p_int("levels", "Custom levels (2–256)", 16, 2, 256)],
    info={"summary": "Reduces the number of gray levels. The 256 input values are cut into L equal intervals; every pixel is replaced by the representative value of its interval. This uses the correct formula from the slides (the lab's *4/256*50 version overflows uint8).",
          "formula": "step = 256/L      q = floor(f / step)      g = q · 255/(L−1)",
          "inputs": "Bits or custom L", "outputs": "Quantized image, level table, staircase mapping, MSE/PSNR"})
def quantize_uniform_op(img, p, ctx):
    levels = p["levels"] if p["mode"] == "custom" else 2 ** int(p["mode"])
    out = quantize_uniform(img, levels)
    step = L / levels
    rows = [[k, f"{int(np.ceil(k * step))} – {int(np.ceil((k + 1) * step)) - 1}", int(round(k * 255 / (levels - 1)))] for k in range(min(levels, 64))]
    xs = np.arange(L)
    mapping = quantize_uniform(xs.astype(np.uint8), levels)
    mse, psnr = mse_psnr(img, out)
    return Result(image=out,
                  panels=[{"title": "Quantization mapping (staircase)", "image": plotting.line_chart({"quantized": mapping, "identity": xs}, "Input → output", "Input", "Output")}],
                  tables=[{"title": "Quantization levels" + (" (first 64)" if levels > 64 else ""), "columns": ["Level k", "Input range", "Output value"], "rows": rows}],
                  metrics={"Levels L": levels, "Bits per pixel": f"{np.log2(levels):.2f}", "Step size": f"{step:g}", "MSE": round(mse, 3), "PSNR": fmt_psnr(psnr)},
                  label=f"Quantize {levels} levels")


# ------------------------------------------------------------------ Max-Lloyd
def max_lloyd(hist: np.ndarray, levels: int, iterations: int = 100, tol: float = 1e-3):
    """Lloyd–Max quantizer designed on a 256-bin histogram. Returns (reconstruction levels, thresholds, mse history)."""
    x = np.arange(L, dtype=np.float64)
    h = hist.astype(np.float64)
    r = (np.arange(levels) + 0.5) * L / levels - 0.5                       # start from uniform quantizer
    history = []
    for _ in range(iterations):
        t = (r[:-1] + r[1:]) / 2.0                                         # decision thresholds = midpoints
        cell = np.digitize(x, t)
        new_r = r.copy()
        for k in range(levels):
            w = h[cell == k]
            if w.sum() > 0:
                new_r[k] = (x[cell == k] * w).sum() / w.sum()              # centroid of the cell
        r_prev, r = r, new_r
        t = (r[:-1] + r[1:]) / 2.0
        cell = np.digitize(x, t)
        history.append(float((h * (x - r[cell]) ** 2).sum() / h.sum()))
        if np.abs(r - r_prev).max() < tol:
            break
    return r, (r[:-1] + r[1:]) / 2.0, history


@operation(
    id="quantize_maxlloyd", category="quantization", title="Max-Lloyd quantization",
    params=[p_int("levels", "Levels", 4, 2, 64), p_int("iterations", "Max iterations", 100, 1, 500)],
    info={"summary": "An optimal (minimum mean-square-error) quantizer designed from the image histogram. It alternates two steps: thresholds are the midpoints between reconstruction levels, and each level moves to the centroid of the pixels in its cell. Compared with uniform quantization it spends more levels where the histogram is dense.",
          "formula": "t_k = (r_k + r_{k+1})/2      r_k = Σ i·p(i) / Σ p(i)  over  t_{k−1} < i ≤ t_k",
          "inputs": "Number of levels, iterations", "outputs": "Quantized image, level/threshold table, convergence curve, comparison with uniform MSE"})
def quantize_maxlloyd_op(img, p, ctx):
    hist = np.bincount(img.ravel(), minlength=L)                           # pooled over all channels
    r, t, history = max_lloyd(hist, p["levels"], p["iterations"])
    lut = np.round(r[np.digitize(np.arange(L), t)]).clip(0, 255).astype(np.uint8)
    out = lut[img]
    uni = quantize_uniform(img, p["levels"])
    mse, psnr = mse_psnr(img, out)
    mse_u, psnr_u = mse_psnr(img, uni)
    cell = np.digitize(np.arange(L), t)
    share = [float(hist[cell == k].sum() / hist.sum() * 100) for k in range(p["levels"])]
    bounds = np.concatenate([[0], np.ceil(t), [256]]).astype(int)
    rows = [[k, f"{bounds[k]} – {bounds[k + 1] - 1}", round(float(r[k]), 2), int(lut[min(255, int(round(r[k])))]), f"{share[k]:.2f} %"] for k in range(p["levels"])]
    return Result(image=out,
                  panels=[{"title": "Convergence (distortion per iteration)", "image": plotting.line_chart({"MSE": history}, "Max-Lloyd convergence", "Iteration", "MSE", marker="o")},
                          {"title": "Mapping: Max-Lloyd vs uniform", "image": plotting.line_chart({"Max-Lloyd": lut.astype(float), "Uniform": quantize_uniform(np.arange(L, dtype=np.uint8), p["levels"]).astype(float)}, "Intensity mapping", "Input", "Output")}],
                  tables=[{"title": "Quantization levels", "columns": ["k", "Input interval", "Reconstruction r_k", "Output value", "Pixel share"], "rows": rows}],
                  metrics={"Iterations used": len(history), "MSE (Max-Lloyd)": round(mse, 3), "MSE (uniform)": round(mse_u, 3),
                           "PSNR (Max-Lloyd)": fmt_psnr(psnr), "PSNR (uniform)": fmt_psnr(psnr_u)}, label=f"Max-Lloyd {p['levels']} levels")


# ------------------------------------------------------------------ K-Means
def kmeans_quantize(img: np.ndarray, k: int, seed: int = 0):
    data = img.reshape(-1, 1 if img.ndim == 2 else 3).astype(np.float32)
    step = max(1, len(data) // 50000)
    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(np.ascontiguousarray(data[::step]), k, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    labels = np.empty(len(data), dtype=np.int32)
    for s in range(0, len(data), 400_000):                                 # chunked nearest-centre assignment
        d = ((data[s:s + 400_000, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels[s:s + 400_000] = d.argmin(axis=1)
    out = clip_uint8(centers)[labels].reshape(img.shape)
    return out, centers, labels


@operation(
    id="quantize_kmeans", category="quantization", title="K-Means clustering quantization",
    params=[p_int("k", "Number of clusters K", 4, 2, 64)],
    info={"summary": "Treats every pixel as a point (intensity, or R-G-B for colour) and groups them into K clusters; each pixel is replaced by its cluster centre. For colour images this builds a K-colour palette automatically.",
          "formula": "minimize Σ ‖x_i − c_{label(i)}‖²  by alternating assignment and centre update (K-Means++ start, fixed seed)",
          "inputs": "K", "outputs": "Quantized image, palette, centre table, MSE/PSNR"})
def quantize_kmeans_op(img, p, ctx):
    out, centers, labels = kmeans_quantize(img, p["k"])
    counts = np.bincount(labels, minlength=p["k"])
    centers_u8 = clip_uint8(centers)
    if img.ndim == 2:
        rows = [[i, int(centers_u8[i, 0]), int(counts[i]), f"{counts[i] / labels.size * 100:.2f} %"] for i in range(p["k"])]
        cols = ["Cluster", "Centre (gray)", "Pixels", "Share"]
        sw = np.repeat(centers_u8.reshape(1, -1), 30, axis=0).repeat(max(1, 400 // p["k"]), axis=1)
    else:
        rows = [[i, *map(int, centers_u8[i]), "#%02x%02x%02x" % tuple(centers_u8[i]), int(counts[i]), f"{counts[i] / labels.size * 100:.2f} %"] for i in range(p["k"])]
        cols = ["Cluster", "R", "G", "B", "Hex", "Pixels", "Share"]
        sw = np.repeat(centers_u8.reshape(1, -1, 3), 30, axis=0).repeat(max(1, 400 // p["k"]), axis=1)
    mse, psnr = mse_psnr(img, out)
    return Result(image=out, panels=[{"title": "Cluster centres", "image": sw}], tables=[{"title": "Clusters", "columns": cols, "rows": rows}],
                  metrics={"K": p["k"], "MSE": round(mse, 3), "PSNR": fmt_psnr(psnr)}, label=f"K-Means K={p['k']}")
