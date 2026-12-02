"""
Modules 9, 10, 11 - kernel operations, smoothing / noise reduction, sharpening & edge enhancement.

Everything is built on filter2d(): correlation or convolution (180° rotated kernel) written with NumPy, using
zero / replicate / mirror padding. Colour images are filtered per channel.
Lab sources: Image_Croping-2.py (mean/Gaussian/median/bilateral), EdgeDetection.py (Sobel/Prewitt/Roberts/Canny - here run on
GRAYSCALE as the slide pipeline says, not on the colour image), Lab-2 slides (Gaussian noise).
"""
import re
import time

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..registry import ParamError, Result, operation, p_bool, p_float, p_int, p_select, p_text
from ..services import plotting
from ..utils.imaging import clip_uint8, fmt_psnr, mse_psnr, normalize_uint8, to_gray

PAD_NP = {"zero": "constant", "replicate": "edge", "mirror": "reflect"}
PAD_SCIPY = {"zero": "constant", "replicate": "nearest", "mirror": "mirror"}
PADDING = [("zero", "Zero padding"), ("replicate", "Replicate (repeat border pixels)"), ("mirror", "Mirror (reflect)")]
MAX_KERNEL = 31


# ------------------------------------------------------------------ core engine
def filter2d(img: np.ndarray, kernel, mode: str = "correlation", padding: str = "zero") -> np.ndarray:
    """
    Spatial filtering returning float64 (no clipping).
      correlation : g(x,y) = Σ k(i,j) · f(x+i, y+j)
      convolution : same with the kernel rotated by 180°
    """
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.size == 0:
        raise ParamError("The kernel must be a 2-D matrix.")
    if mode == "convolution":
        k = k[::-1, ::-1]                                         # 180° rotation
    kh, kw = k.shape
    top, left = kh // 2, kw // 2
    bottom, right = kh - 1 - top, kw - 1 - left
    data = img.astype(np.float64)
    pads = ((top, bottom), (left, right)) + ((0, 0),) * (data.ndim - 2)
    padded = np.pad(data, pads, mode=PAD_NP[padding])
    h, w = data.shape[:2]
    out = np.zeros_like(data)
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0:
                out += k[i, j] * padded[i:i + h, j:j + w]
    return out


def to_display(arr: np.ndarray, scale: str) -> np.ndarray:
    if scale == "abs":
        return clip_uint8(np.abs(arr))
    if scale == "normalize":
        return normalize_uint8(arr)
    if scale == "offset":
        return clip_uint8(arr + 128)
    return clip_uint8(arr)


SCALES = [("clip", "Clip to 0–255"), ("abs", "Absolute value, clip"), ("normalize", "Stretch min–max to 0–255"), ("offset", "Add 128 (show negatives)")]

PRESETS = {
    "identity": ([[0, 0, 0], [0, 1, 0], [0, 0, 0]], "Identity"),
    "box3": ([[1, 1, 1], [1, 1, 1], [1, 1, 1]], "Box 3×3 (÷9)"),
    "box5": (np.ones((5, 5)), "Box 5×5 (÷25)"),
    "gauss3": ([[1, 2, 1], [2, 4, 2], [1, 2, 1]], "Gaussian-like 3×3 (÷16)"),
    "gauss5": ([[1, 4, 6, 4, 1], [4, 16, 24, 16, 4], [6, 24, 36, 24, 6], [4, 16, 24, 16, 4], [1, 4, 6, 4, 1]], "Binomial 5×5 (÷256)"),
    "sobel_x": ([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "Sobel X (vertical edges)"),
    "sobel_y": ([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], "Sobel Y (horizontal edges)"),
    "prewitt_x": ([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], "Prewitt X"),
    "laplace4": ([[0, 1, 0], [1, -4, 1], [0, 1, 0]], "Laplacian (4-neighbour)"),
    "laplace8": ([[1, 1, 1], [1, -8, 1], [1, 1, 1]], "Laplacian (8-neighbour)"),
    "sharpen": ([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], "Sharpen"),
    "emboss": ([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], "Emboss"),
    "shift": ([[0, 0, 0], [0, 0, 1], [0, 0, 0]], "Shift left by 1 (shows correlation vs convolution)"),
}
PRESET_OPTIONS = [(k, v[1]) for k, v in PRESETS.items()] + [("custom", "Custom (type below)")]
KERNEL_HELP = "Rows separated by ; or new line, values by space or comma. Example: 0 1 0; 1 -4 1; 0 1 0"


def parse_kernel(text: str) -> np.ndarray:
    rows = [r for r in re.split(r"[;\n]+", text.strip()) if r.strip()]
    if not rows:
        raise ParamError("Enter a kernel, for example: 1 1 1; 1 1 1; 1 1 1")
    try:
        mat = [[float(v) for v in re.split(r"[\s,]+", r.strip()) if v] for r in rows]
    except ValueError:
        raise ParamError("The kernel may only contain numbers.")
    if len({len(r) for r in mat}) != 1:
        raise ParamError("Every kernel row must have the same number of values.")
    k = np.array(mat, dtype=np.float64)
    if k.shape[0] > MAX_KERNEL or k.shape[1] > MAX_KERNEL:
        raise ParamError(f"Kernels up to {MAX_KERNEL}×{MAX_KERNEL} are supported.")
    if not np.isfinite(k).all():
        raise ParamError("The kernel contains an invalid number.")
    return k


def get_kernel(p) -> np.ndarray:
    k = parse_kernel(p["custom"]) if p["preset"] == "custom" else np.asarray(PRESETS[p["preset"]][0], dtype=np.float64)
    if p.get("normalize") and abs(k.sum()) > 1e-12:
        k = k / k.sum()
    return k


def kernel_table(k, title="Kernel"):
    return {"title": title, "columns": [str(i) for i in range(k.shape[1])], "rows": [[f"{v:g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.4f}" for v in row] for row in k]}


OPENCV_SMALL_GAUSSIAN = {1: [1.0], 3: [0.25, 0.5, 0.25], 5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
                         7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]}


def gaussian_kernel_1d(size: int, sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian. sigma = 0 behaves like cv2.GaussianBlur: fixed binomial kernels for sizes ≤ 7
    (e.g. [1 4 6 4 1]/16 - exactly what the lab's GaussianBlur(img,(5,5),0) used), formula-based sigma above."""
    if sigma <= 0:
        if size in OPENCV_SMALL_GAUSSIAN:
            return np.array(OPENCV_SMALL_GAUSSIAN[size])
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    x = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


KERNEL_PARAMS = [p_select("preset", "Kernel", "gauss3", PRESET_OPTIONS), p_text("custom", "Custom kernel", "0 1 0; 1 -4 1; 0 1 0", help=KERNEL_HELP, multiline=True),
                 p_bool("normalize", "Divide by the kernel sum (keeps brightness)", True)]


# ------------------------------------------------------------------ Module 9
@operation(
    id="kernel_filter", category="spatial", title="Correlation / convolution with any kernel",
    params=[*KERNEL_PARAMS, p_select("mode", "Operation", "correlation", [("correlation", "Spatial correlation"), ("convolution", "Spatial convolution (kernel rotated 180°)")]),
            p_select("padding", "Border padding", "zero", PADDING), p_select("scale", "Output scaling", "clip", SCALES)],
    info={"summary": "Slides a small matrix (kernel) over the image. Correlation multiplies the kernel with the neighbourhood as it is; convolution first rotates the kernel by 180°. For symmetric kernels they give the same result; for asymmetric ones (try 'Shift left by 1') they differ. Padding decides what is assumed outside the image.",
          "formula": "Correlation: g(x,y) = Σₛ Σₜ w(s,t)·f(x+s, y+t)\nConvolution: g(x,y) = Σₛ Σₜ w(s,t)·f(x−s, y−t)",
          "inputs": "Kernel (preset or custom), operation, padding, output scaling", "outputs": "Filtered image, the kernel actually used (rotated for convolution)"})
def kernel_filter(img, p, ctx):
    k = get_kernel(p)
    raw = filter2d(img, k, p["mode"], p["padding"])
    out = to_display(raw, p["scale"])
    tables = [kernel_table(k, "Kernel as entered")]
    if p["mode"] == "convolution":
        tables.append(kernel_table(k[::-1, ::-1], "Kernel after 180° rotation (what is actually slid over the image)"))
    return Result(image=out, tables=tables, metrics={"Kernel size": f"{k.shape[0]}×{k.shape[1]}", "Kernel sum": round(float(k.sum()), 6),
                                                    "Raw output range": f"{raw.min():.1f} … {raw.max():.1f}", "Padding": p["padding"]},
                  label=f"{p['mode'].title()} {k.shape[0]}x{k.shape[1]}")


@operation(
    id="kernel_step_demo", category="spatial", title="Step-by-step kernel calculation", mode="analysis",
    params=[*KERNEL_PARAMS, p_select("mode", "Operation", "correlation", [("correlation", "Correlation"), ("convolution", "Convolution")]),
            p_select("padding", "Border padding", "zero", PADDING),
            p_int("x", "Pixel x", 10, 0, 100000, pick="x", group="p"), p_int("y", "Pixel y", 10, 0, 100000, pick="y", group="p")],
    info={"summary": "Shows exactly how one output pixel is computed: the neighbourhood under the kernel, the kernel (rotated for convolution), the element-by-element products, and their sum. The result is checked against the full-image filter.",
          "formula": "g(x,y) = Σ (neighbourhood ∘ kernel)", "inputs": "Kernel, operation, padding, pixel position", "outputs": "Neighbourhood, kernel, product matrix, sum"})
def kernel_step_demo(img, p, ctx):
    g = to_gray(img)
    h, w = g.shape
    if not (0 <= p["x"] < w and 0 <= p["y"] < h):
        raise ParamError(f"Pixel ({p['x']}, {p['y']}) is outside the {w}×{h} image.")
    k = get_kernel(p)
    ku = k[::-1, ::-1] if p["mode"] == "convolution" else k
    kh, kw = ku.shape
    top, left = kh // 2, kw // 2
    padded = np.pad(g.astype(np.float64), ((top, kh - 1 - top), (left, kw - 1 - left)), mode=PAD_NP[p["padding"]])
    region = padded[p["y"]:p["y"] + kh, p["x"]:p["x"] + kw]
    prod = region * ku
    total = float(prod.sum())
    full = filter2d(g, k, p["mode"], p["padding"])[p["y"], p["x"]]
    fm = lambda m, t: {"title": t, "columns": [str(i) for i in range(m.shape[1])], "rows": [[f"{v:g}" if float(v).is_integer() else f"{v:.4f}" for v in row] for row in m]}
    return Result(tables=[fm(region, f"1) Neighbourhood of pixel ({p['x']}, {p['y']}) (padding: {p['padding']})"),
                          fm(ku, "2) Kernel" + (" rotated by 180°" if p["mode"] == "convolution" else "")),
                          fm(prod, "3) Element-wise products"), {"title": "4) Sum of all products", "columns": ["Sum", "Check: full-image filter"], "rows": [[f"{total:.4f}", f"{full:.4f}"]]}],
                  metrics={"Output value (before clipping)": round(total, 4), "Clipped to 0–255": int(np.clip(round(total), 0, 255)), "Matches full filter": bool(abs(total - full) < 1e-6)})


def kernel_rank1(k: np.ndarray):
    """SVD split k ≈ σ₁·u·vᵀ; returns (col vector, row vector, singular values)."""
    u, s, vt = np.linalg.svd(k)
    root = np.sqrt(s[0])
    return u[:, 0] * root, vt[0, :] * root, s


@operation(
    id="separable_filter", category="spatial", title="Separable vs non-separable filtering",
    params=[p_select("kind", "Kernel", "gaussian", [("gaussian", "Gaussian"), ("box", "Box (average)"), ("sobel_x", "Sobel X"), ("sobel_y", "Sobel Y"), ("custom", "Custom")]),
            p_int("size", "Size (odd)", 15, 3, 31, step=2), p_float("sigma", "Sigma (Gaussian, 0 = auto)", 0.0, 0.0, 20.0, step=0.1),
            p_text("custom", "Custom kernel", "1 2 1; 2 4 2; 1 2 1", help=KERNEL_HELP, multiline=True), p_select("padding", "Border padding", "mirror", PADDING)],
    info={"summary": "A kernel is separable when it equals the product of a column vector and a row vector. Filtering then needs two 1-D passes (2k multiplications per pixel) instead of one 2-D pass (k² per pixel) and gives the same result. The SVD tells whether a custom kernel is separable (only one non-zero singular value).",
          "formula": "K = v·uᵀ  ⇒  f ⊛ K = (f ⊛ uᵀ) ⊛ v      cost: k² → 2k multiplications per pixel",
          "inputs": "Kernel type, size, sigma, padding", "outputs": "Filtered image (separable result), timing and numerical difference vs the full 2-D filter, singular values"})
def separable_filter(img, p, ctx):
    s = p["size"] | 1
    if p["kind"] == "gaussian":
        g1 = gaussian_kernel_1d(s, p["sigma"]); col, row = g1, g1
    elif p["kind"] == "box":
        col = row = np.full(s, 1.0 / s)
    elif p["kind"] == "sobel_x":
        col, row = np.array([1, 2, 1.0]), np.array([-1, 0, 1.0])
    elif p["kind"] == "sobel_y":
        col, row = np.array([-1, 0, 1.0]), np.array([1, 2, 1.0])
    else:
        k = parse_kernel(p["custom"])
        col, row, sv = kernel_rank1(k)
        if sv[1:].size and sv[1] > 1e-9 * sv[0]:
            raise ParamError(f"This kernel is NOT separable (rank {int((sv > 1e-9 * sv[0]).sum())}; singular values {np.round(sv, 4).tolist()}). Try Gaussian, box or Sobel.")
    k2 = np.outer(col, row)
    t0 = time.perf_counter(); full = filter2d(img, k2, "correlation", p["padding"]); t_full = time.perf_counter() - t0
    t0 = time.perf_counter()
    sep = filter2d(filter2d(img, row[None, :], "correlation", p["padding"]), col[:, None], "correlation", p["padding"])
    t_sep = time.perf_counter() - t0
    diff = float(np.abs(full - sep).max())
    sing = np.linalg.svd(k2, compute_uv=False)
    d = np.abs(full - sep)
    d = d.mean(axis=2) if d.ndim == 3 else d
    return Result(image=clip_uint8(np.abs(sep) if p["kind"].startswith("sobel") else sep),
                  panels=[{"title": "Difference |2-D − separable| (×1000, black = identical)", "image": clip_uint8(d * 1000)}],
                  tables=[kernel_table(k2, f"2-D kernel ({k2.shape[0]}×{k2.shape[1]}) = column ⊗ row"), {"title": "Singular values of the kernel", "columns": [f"σ{i + 1}" for i in range(min(5, len(sing)))], "rows": [[f"{v:.5f}" for v in sing[:5]]]}],
                  metrics={"Max |2-D − separable|": f"{diff:.2e}", "Multiplications per pixel (2-D)": k2.size, "Multiplications per pixel (separable)": len(col) + len(row),
                           "Time 2-D": f"{t_full * 1000:.1f} ms", "Time separable": f"{t_sep * 1000:.1f} ms", "Speed-up": f"{t_full / max(t_sep, 1e-9):.1f}×", "Separable": "yes (rank 1)"},
                  label=f"Separable {p['kind']} {s}")


# ------------------------------------------------------------------ Module 10: noise + smoothing
def add_noise_array(img, kind, mean, std, density, salt_ratio, seed):
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return clip_uint8(img.astype(np.float64) + rng.normal(mean, std, img.shape))
    if kind == "uniform":
        return clip_uint8(img.astype(np.float64) + rng.uniform(-std * 1.732, std * 1.732, img.shape))      # std matches the Gaussian setting
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < density * salt_ratio] = 255
    out[(r >= density * salt_ratio) & (r < density)] = 0
    return out


@operation(
    id="add_noise", category="spatial", title="Add noise (Gaussian / salt & pepper / uniform)",
    params=[p_select("kind", "Noise type", "gaussian", [("gaussian", "Gaussian"), ("salt_pepper", "Salt & pepper"), ("uniform", "Uniform")]),
            p_float("mean", "Gaussian mean", 0.0, -50.0, 50.0, step=0.5), p_float("std", "Standard deviation (Gaussian / uniform)", 15.0, 0.0, 100.0, step=0.5),
            p_float("density", "Salt & pepper density", 0.05, 0.0, 0.8, step=0.01), p_float("salt_ratio", "Fraction that is salt (white)", 0.5, 0.0, 1.0, step=0.05),
            p_int("seed", "Random seed", 1, 0, 999999)],
    info={"summary": "Creates test noise so the denoising filters can be tried. Gaussian noise adds a random value drawn from N(mean, σ²) to every pixel (the lab used mean 0, σ = 2); salt-and-pepper sets random pixels to pure white or black. The seed makes results repeatable.",
          "formula": "Gaussian: g = clip(f + n),  n ~ N(μ, σ²)      Salt & pepper: pixel → 255 (prob. d·s) or 0 (prob. d·(1−s))",
          "inputs": "Noise type and strength, seed", "outputs": "Noisy image and its PSNR against the clean input"})
def add_noise(img, p, ctx):
    out = add_noise_array(img, p["kind"], p["mean"], p["std"], p["density"], p["salt_ratio"], p["seed"])
    mse, ps = mse_psnr(img, out)
    return Result(image=out, metrics={"Noise": p["kind"], "MSE vs clean": round(mse, 3), "PSNR vs clean": fmt_psnr(ps)}, label=f"Noise {p['kind']}")


def _odd(n):
    return int(n) | 1


@operation(
    id="box_filter", category="spatial", title="Averaging (box) filter",
    params=[p_int("size", "Window size N (odd): 3 = 3×3, 5 = 5×5, …", 3, 3, 51, step=2), p_select("padding", "Border padding", "replicate", PADDING)],
    info={"summary": "Replaces every pixel by the mean of its N×N neighbourhood. Larger N removes more noise but blurs more. 3×3 and 5×5 are the usual choices; any odd N up to 51 is allowed.",
          "formula": "g(x,y) = (1/N²) Σ f(x+s, y+t)       kernel = N×N matrix of 1/N²", "inputs": "Window size, padding", "outputs": "Smoothed image, kernel"})
def box_filter(img, p, ctx):
    n = _odd(p["size"])
    k = np.full((n, n), 1.0 / n ** 2)
    out = clip_uint8(filter2d(img, k, "correlation", p["padding"]))
    return Result(image=out, tables=[kernel_table(k, f"{n}×{n} averaging kernel")] if n <= 7 else [], metrics={"Window": f"{n}×{n}", "Kernel weight each": f"1/{n * n}"}, label=f"Average {n}x{n}")


WEIGHTED = {"w3": ([[1, 2, 1], [2, 4, 2], [1, 2, 1]], "3×3 weights 1-2-1 (÷16)"), "w5": (PRESETS["gauss5"][0], "5×5 binomial (÷256)"),
            "center": ([[1, 1, 1], [1, 8, 1], [1, 1, 1]], "3×3 centre-weighted (÷16)"), "cross": ([[0, 1, 0], [1, 4, 1], [0, 1, 0]], "3×3 cross (÷8)")}


@operation(
    id="weighted_filter", category="spatial", title="Weighted averaging filter",
    params=[p_select("preset", "Weights", "w3", [(k, v[1]) for k, v in WEIGHTED.items()] + [("custom", "Custom")]),
            p_text("custom", "Custom weights", "1 2 1; 2 4 2; 1 2 1", help=KERNEL_HELP, multiline=True), p_select("padding", "Border padding", "replicate", PADDING)],
    info={"summary": "Like the box filter but the centre pixels count more than the outer ones, so edges are preserved better. The weights are divided by their sum so brightness does not change.",
          "formula": "g(x,y) = Σ w(s,t) f(x+s,y+t) / Σ w(s,t)", "inputs": "Weight matrix, padding", "outputs": "Smoothed image, normalised kernel"})
def weighted_filter(img, p, ctx):
    k = parse_kernel(p["custom"]) if p["preset"] == "custom" else np.asarray(WEIGHTED[p["preset"]][0], float)
    if k.sum() <= 0:
        raise ParamError("The weights must have a positive sum.")
    k = k / k.sum()
    return Result(image=clip_uint8(filter2d(img, k, "correlation", p["padding"])), tables=[kernel_table(k, "Normalised weights")], label="Weighted average")


@operation(
    id="gaussian_filter", category="spatial", title="Gaussian filter",
    params=[p_int("size", "Kernel size (odd)", 5, 3, 51, step=2), p_float("sigma", "Sigma (0 = automatic from size)", 0.0, 0.0, 20.0, step=0.1), p_select("padding", "Border padding", "mirror", PADDING)],
    info={"summary": "Weights fall off smoothly with distance from the centre, so blurring is natural-looking and has no box-shaped artefacts. Sigma controls the width: large sigma = strong blur. (The lab used a 5×5 kernel with sigma 0, i.e. automatic.)",
          "formula": "G(x,y) = (1/2πσ²) exp(−(x²+y²)/2σ²), normalised to sum 1; separable into two 1-D Gaussians", "inputs": "Size, sigma, padding", "outputs": "Blurred image and the 1-D kernel values"})
def gaussian_filter(img, p, ctx):
    n = _odd(p["size"])
    g = gaussian_kernel_1d(n, p["sigma"])
    k = np.outer(g, g)
    out = clip_uint8(filter2d(filter2d(img, g[None, :], "correlation", p["padding"]), g[:, None], "correlation", p["padding"]))
    sigma = p["sigma"] if p["sigma"] > 0 else ("binomial (OpenCV fixed kernel)" if n in OPENCV_SMALL_GAUSSIAN else 0.3 * ((n - 1) * 0.5 - 1) + 0.8)
    return Result(image=out, tables=[{"title": "1-D Gaussian kernel (apply along rows then columns)", "columns": [str(i) for i in range(n)], "rows": [[f"{v:.4f}" for v in g]]}],
                  metrics={"Size": f"{n}×{n}", "Sigma used": (round(float(sigma), 4) if not isinstance(sigma, str) else sigma), "Kernel sum": round(float(k.sum()), 6)}, label=f"Gaussian {n}x{n}")


def order_filter_array(img, kind, size, padding):
    mode = PAD_SCIPY[padding]
    fn = {"median": lambda a: ndi.median_filter(a, size=size, mode=mode), "min": lambda a: ndi.minimum_filter(a, size=size, mode=mode),
          "max": lambda a: ndi.maximum_filter(a, size=size, mode=mode),
          "midpoint": lambda a: ((ndi.minimum_filter(a.astype(np.uint16), size=size, mode=mode) + ndi.maximum_filter(a.astype(np.uint16), size=size, mode=mode)) // 2).astype(np.uint8)}[kind]
    if img.ndim == 2:
        return fn(img)
    return np.dstack([fn(np.ascontiguousarray(img[:, :, c])) for c in range(3)])


@operation(
    id="order_filter", category="spatial", title="Median / Min / Max filters",
    params=[p_select("kind", "Filter", "median", [("median", "Median"), ("min", "Minimum (erodes bright)"), ("max", "Maximum (dilates bright)"), ("midpoint", "Midpoint ((min+max)/2)")]),
            p_int("size", "Window size N (odd)", 3, 3, 51, step=2), p_select("padding", "Border padding", "replicate", PADDING)],
    info={"summary": "Order-statistic filters sort the N×N neighbourhood and pick one value. The median removes salt-and-pepper (impulse) noise while keeping edges sharp; min removes bright specks (salt) and grows dark regions; max removes dark specks (pepper) and grows bright regions.",
          "formula": "g(x,y) = median / min / max { f(x+s, y+t) : (s,t) in N×N window }", "inputs": "Filter type, window size, padding", "outputs": "Filtered image"})
def order_filter(img, p, ctx):
    n = _odd(p["size"])
    return Result(image=order_filter_array(img, p["kind"], n, p["padding"]), metrics={"Window": f"{n}×{n}"}, label=f"{p['kind'].title()} {n}x{n}")


@operation(
    id="bilateral_filter", category="spatial", title="Bilateral filter (edge-preserving)",
    params=[p_int("d", "Neighbourhood diameter", 9, 3, 25), p_float("sigma_color", "Sigma colour", 75.0, 1.0, 250.0, step=1.0), p_float("sigma_space", "Sigma space", 75.0, 1.0, 250.0, step=1.0)],
    info={"summary": "Smooths flat regions but not across edges: each neighbour's weight depends on both distance and intensity difference. From the lab (cv2.bilateralFilter(img, 9, 75, 75)).",
          "formula": "g(p) = Σ_q f(q)·G_s(‖p−q‖)·G_r(|f(p)−f(q)|) / normaliser", "inputs": "Diameter, sigma colour, sigma space", "outputs": "Smoothed image with edges kept"})
def bilateral_filter(img, p, ctx):
    return Result(image=cv2.bilateralFilter(img, p["d"], p["sigma_color"], p["sigma_space"]), label="Bilateral")


DENOISERS = {"mean3": ("Mean 3×3", lambda a: clip_uint8(filter2d(a, np.full((3, 3), 1 / 9), "correlation", "replicate"))),
             "mean5": ("Mean 5×5", lambda a: clip_uint8(filter2d(a, np.full((5, 5), 1 / 25), "correlation", "replicate"))),
             "gauss5": ("Gaussian 5×5", lambda a: cv2.GaussianBlur(a, (5, 5), 0)),
             "median3": ("Median 3×3", lambda a: order_filter_array(a, "median", 3, "replicate")),
             "median5": ("Median 5×5", lambda a: order_filter_array(a, "median", 5, "replicate"))}


@operation(
    id="salt_pepper_removal", category="spatial", title="Salt-and-pepper noise removal (comparison)",
    params=[p_bool("add", "Add synthetic salt & pepper noise first", True), p_float("density", "Noise density", 0.08, 0.0, 0.6, step=0.01),
            p_select("apply_filter", "Filter to keep as result", "median3", [(k, v[0]) for k, v in DENOISERS.items()]), p_int("seed", "Random seed", 1, 0, 999999)],
    info={"summary": "Adds impulse noise to the current image (optional) and removes it with five filters so you can compare them numerically. The median filter wins because impulses are outliers that the median ignores, while mean and Gaussian filters smear them into neighbours.",
          "formula": "PSNR = 10·log₁₀(255² / MSE)  (higher = closer to the clean image)", "inputs": "Noise on/off and density, filter to keep", "outputs": "Noisy image, all five restorations, PSNR table, chosen restoration as result"})
def salt_pepper_removal(img, p, ctx):
    noisy = add_noise_array(img, "salt_pepper", 0, 0, p["density"], 0.5, p["seed"]) if p["add"] else img
    panels, rows, results = [{"title": "Input to the filters" + (" (noise added)" if p["add"] else ""), "image": noisy}], [], {}
    if p["add"]:
        _, base = mse_psnr(img, noisy)
        rows.append(["Noisy image (no filter)", "—", fmt_psnr(base)])
    for key, (name, fn) in DENOISERS.items():
        res = fn(noisy)
        results[key] = res
        panels.append({"title": name, "image": res})
        if p["add"]:
            m, ps = mse_psnr(img, res)
            rows.append([name, f"{m:.2f}", fmt_psnr(ps)])
    best = max(results, key=lambda k: mse_psnr(img, results[k])[1]) if p["add"] else None
    return Result(image=results[p["apply_filter"]], panels=panels,
                  tables=[{"title": "Restoration quality against the clean image", "columns": ["Method", "MSE", "PSNR"], "rows": rows}] if rows else [],
                  metrics={"Best filter": DENOISERS[best][0]} if best else {"Note": "PSNR needs the clean image: tick 'Add synthetic noise' to measure it."}, label=f"Denoise {DENOISERS[p['apply_filter']][0]}")


# ------------------------------------------------------------------ Module 11: derivatives / edges / sharpening
GRADIENT_KERNELS = {
    "sobel": (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float), np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float)),
    "prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], float), np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], float)),
    "scharr": (np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], float), np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], float)),
    "roberts": (np.array([[1, 0], [0, -1]], float), np.array([[0, 1], [-1, 0]], float)),
}


def gradients(gray, operator, padding="mirror"):
    kx, ky = GRADIENT_KERNELS[operator]
    return filter2d(gray, kx, "correlation", padding), filter2d(gray, ky, "correlation", padding)


@operation(
    id="gradient_edges", category="spatial", title="First-derivative edge detection (Sobel / Prewitt / Roberts / Scharr)",
    params=[p_select("operator", "Operator", "sobel", [("sobel", "Sobel"), ("prewitt", "Prewitt"), ("roberts", "Roberts cross"), ("scharr", "Scharr")]),
            p_select("magnitude", "Magnitude", "l2", [("l2", "√(Gx² + Gy²)"), ("l1", "|Gx| + |Gy|")]),
            p_select("show", "Result image", "magnitude", [("magnitude", "Gradient magnitude"), ("gx", "Horizontal gradient Gx (vertical edges)"), ("gy", "Vertical gradient Gy (horizontal edges)"), ("direction", "Gradient direction (hue)")]),
            p_float("threshold", "Binary edge threshold (% of max, 0 = off)", 0.0, 0.0, 100.0, step=1.0)],
    info={"summary": "The gradient of the intensity points toward the steepest brightening; its length is large at edges. Gx responds to vertical edges, Gy to horizontal edges. Following the lab slides the filter runs on the grayscale image (the lab script filtered the colour image directly). Magnitude is stretched to 0–255 for display, as in the lab.",
          "formula": "G = [Gx, Gy] = [∂f/∂x, ∂f/∂y]   |G| = √(Gx² + Gy²)   θ = atan2(Gy, Gx)\nSobel Gx = [[−1 0 1],[−2 0 2],[−1 0 1]]",
          "inputs": "Operator, magnitude type, result to show, optional threshold", "outputs": "Edge map plus Gx, Gy, magnitude and direction panels"})
def gradient_edges(img, p, ctx):
    g = to_gray(img)
    gx, gy = gradients(g, p["operator"])
    mag = np.hypot(gx, gy) if p["magnitude"] == "l2" else np.abs(gx) + np.abs(gy)
    mag_u8 = normalize_uint8(mag)
    ang = np.arctan2(gy, gx)
    hsv = np.dstack([((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8), np.full(g.shape, 255, np.uint8), mag_u8])
    direction = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    panels = [{"title": "Gx", "image": normalize_uint8(np.abs(gx))}, {"title": "Gy", "image": normalize_uint8(np.abs(gy))},
              {"title": "Magnitude", "image": mag_u8}, {"title": "Direction (hue) × magnitude", "image": direction}]
    out = {"magnitude": mag_u8, "gx": normalize_uint8(np.abs(gx)), "gy": normalize_uint8(np.abs(gy)), "direction": direction}[p["show"]]
    if p["threshold"] > 0:
        out = np.where(mag > mag.max() * p["threshold"] / 100, 255, 0).astype(np.uint8)
    return Result(image=out, panels=panels, tables=[kernel_table(GRADIENT_KERNELS[p["operator"]][0], f"{p['operator'].title()} Gx kernel"), kernel_table(GRADIENT_KERNELS[p["operator"]][1], "Gy kernel")],
                  metrics={"Max gradient": round(float(mag.max()), 2), "Mean gradient": round(float(mag.mean()), 3)}, label=f"{p['operator'].title()} edges")


@operation(
    id="canny_edges", category="spatial", title="Canny edge detector",
    params=[p_int("low", "Low threshold", 100, 0, 500), p_int("high", "High threshold", 200, 0, 500), p_select("aperture", "Sobel aperture", "3", [("3", "3"), ("5", "5"), ("7", "7")]),
            p_float("blur", "Pre-blur sigma (0 = none)", 0.0, 0.0, 5.0, step=0.1), p_bool("l2", "Accurate L2 gradient magnitude", False)],
    info={"summary": "The multi-stage detector from the lab (cv2.Canny(img, 100, 200)): smoothing, gradient, non-maximum suppression (thin edges), double threshold and hysteresis (weak edges kept only if connected to strong ones).",
          "formula": "edges = hysteresis( NMS(|∇(G_σ ∗ f)|), T_low, T_high )", "inputs": "Low/high thresholds, aperture, pre-blur", "outputs": "Thin binary edge map (grayscale input)"})
def canny_edges(img, p, ctx):
    if p["low"] > p["high"]:
        raise ParamError("Low threshold must not exceed the high threshold.")
    g = to_gray(img)
    if p["blur"] > 0:
        g = cv2.GaussianBlur(g, (0, 0), p["blur"])
    out = cv2.Canny(g, p["low"], p["high"], apertureSize=int(p["aperture"]), L2gradient=p["l2"])
    return Result(image=out, metrics={"Edge pixels": int((out > 0).sum()), "Edge density": f"{(out > 0).mean() * 100:.2f} %"}, label="Canny")


LAPLACIANS = {"4": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float), "8": np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], float)}


@operation(
    id="laplacian_edges", category="spatial", title="Laplacian (second derivative)",
    params=[p_select("kernel", "Kernel", "4", [("4", "4-neighbour"), ("8", "8-neighbour (includes diagonals)")]),
            p_select("show", "Display", "abs", [("abs", "Absolute response (edges bright)"), ("signed", "Signed (+128)")]), p_select("padding", "Border padding", "mirror", PADDING)],
    info={"summary": "The Laplacian measures how much a pixel differs from the average of its neighbours; it responds to edges and isolated points in all directions and gives a positive and a negative response on the two sides of an edge (zero-crossing at the edge).",
          "formula": "∇²f = ∂²f/∂x² + ∂²f/∂y² = f(x+1,y)+f(x−1,y)+f(x,y+1)+f(x,y−1) − 4f(x,y)", "inputs": "Kernel, display, padding", "outputs": "Edge response image"})
def laplacian_edges(img, p, ctx):
    g = to_gray(img)
    lap = filter2d(g, LAPLACIANS[p["kernel"]], "correlation", p["padding"])
    out = normalize_uint8(np.abs(lap)) if p["show"] == "abs" else clip_uint8(lap + 128)
    return Result(image=out, tables=[kernel_table(LAPLACIANS[p["kernel"]], "Laplacian kernel")], metrics={"Min / Max response": f"{lap.min():.0f} / {lap.max():.0f}"}, label=f"Laplacian {p['kernel']}-nbr")


@operation(
    id="laplacian_sharpen", category="spatial", title="Laplacian sharpening",
    params=[p_select("kernel", "Kernel", "4", [("4", "4-neighbour"), ("8", "8-neighbour")]), p_float("strength", "Strength c", 1.0, 0.0, 5.0, step=0.1), p_select("padding", "Border padding", "mirror", PADDING)],
    info={"summary": "Subtracts the Laplacian from the image (for the standard negative-centre kernel). Edges get a dark/bright overshoot, which the eye reads as extra sharpness.",
          "formula": "g(x,y) = f(x,y) − c·∇²f(x,y)    (centre coefficient negative)", "inputs": "Kernel, strength c", "outputs": "Sharpened image and the Laplacian detail layer"})
def laplacian_sharpen(img, p, ctx):
    lap = filter2d(img, LAPLACIANS[p["kernel"]], "correlation", p["padding"])
    out = clip_uint8(img.astype(np.float64) - p["strength"] * lap)
    return Result(image=out, panels=[{"title": "Laplacian (detail layer, +128)", "image": clip_uint8(lap + 128)}], label=f"Laplacian sharpen c={p['strength']:g}")


def _unsharp(img, sigma, amount):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    mask = img.astype(np.float64) - blur.astype(np.float64)
    return clip_uint8(img.astype(np.float64) + amount * mask), blur, mask


@operation(
    id="unsharp_mask", category="spatial", title="Unsharp masking",
    params=[p_float("sigma", "Blur sigma", 2.0, 0.3, 20.0, step=0.1), p_float("amount", "Amount k (1 = classic unsharp mask)", 1.0, 0.0, 5.0, step=0.1)],
    info={"summary": "Blurs the image, subtracts the blur to get a 'mask' containing only the fine detail, and adds that mask back. k = 1 is classic unsharp masking.",
          "formula": "mask = f − f_blur      g = f + k·mask", "inputs": "Blur sigma, amount", "outputs": "Sharpened image, blurred image, detail mask"})
def unsharp_mask(img, p, ctx):
    out, blur, mask = _unsharp(img, p["sigma"], p["amount"])
    return Result(image=out, panels=[{"title": "Blurred f̄", "image": blur}, {"title": "Mask f − f̄ (+128)", "image": clip_uint8(mask + 128)}], label=f"Unsharp σ={p['sigma']:g} k={p['amount']:g}")


@operation(
    id="high_boost", category="spatial", title="High-boost filtering",
    params=[p_float("sigma", "Blur sigma", 2.0, 0.3, 20.0, step=0.1), p_float("A", "Boost factor A (≥ 1)", 2.5, 1.0, 6.0, step=0.1)],
    info={"summary": "High-boost filtering computes A·f − blur = (A−1)·f + (f − blur): the detail layer plus (A−1) copies of the original. A = 1 gives only the detail (high-pass) image, A = 2 is identical to unsharp masking with k = 1, and A > 2 boosts the detail relative to the plain image even more.",
          "formula": "g = A·f − f_blur = (A−1)·f + (f − f_blur)      (A = 2  ⇔  unsharp mask k = 1)", "inputs": "Blur sigma, A", "outputs": "High-boost image and detail mask"})
def high_boost(img, p, ctx):
    blur = cv2.GaussianBlur(img, (0, 0), p["sigma"])
    out = clip_uint8(p["A"] * img.astype(np.float64) - blur.astype(np.float64))
    return Result(image=out, panels=[{"title": "Blurred f̄", "image": blur}], metrics={"A": p["A"]}, label=f"High-boost A={p['A']:g}")
