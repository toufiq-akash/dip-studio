"""
Modules 2 (Intensity & Color) plus colour-space / brightness-contrast material from Lab 1 & 2.

Adapted from the lab scripts:
  - rice/flower scripts: grayscale (BGR2GRAY), 255 - img negative, Image_Contrast*.py (alpha, beta)
  - Lab 1 slides: RGB->HSV/LAB/YCrCb via OpenCV, RGB->HSI by the slide formulas, indexed images
"""
import cv2
import numpy as np
from PIL import Image

from ..registry import Result, operation, p_bool, p_float, p_int, p_select
from ..services import plotting
from ..utils.imaging import clip_uint8, normalize_uint8, to_gray, to_rgb


# ------------------------------------------------------------------ grayscale
@operation(
    id="grayscale", category="intensity", title="Grayscale conversion",
    params=[p_select("method", "Method", "opencv", [
        ("opencv", "OpenCV / BT.601  (0.299R + 0.587G + 0.114B)"),
        ("bt709", "BT.709  (0.2126R + 0.7152G + 0.0722B)"),
        ("average", "Simple average  ((R+G+B)/3)")])],
    info={"summary": "Collapses the three colour channels into one intensity channel. The eye is most sensitive to green, so weighted methods look more natural than a plain average.",
          "formula": "Gray = wR·R + wG·G + wB·B     (BT.601: 0.299, 0.587, 0.114)",
          "inputs": "Method (weights)", "outputs": "Single-channel 8-bit image"})
def grayscale(img, p, ctx):
    if img.ndim == 2:
        return Result(image=img.copy(), message="Image is already grayscale.", label="Grayscale (no change)")
    if p["method"] == "opencv":
        out = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)          # same call as the lab's BGR2GRAY
        weights = "0.299 / 0.587 / 0.114"
    elif p["method"] == "bt709":
        out = clip_uint8(img[:, :, 0] * 0.2126 + img[:, :, 1] * 0.7152 + img[:, :, 2] * 0.0722)
        weights = "0.2126 / 0.7152 / 0.0722"
    else:
        out = clip_uint8(img.astype(np.float64).mean(axis=2))
        weights = "1/3 each"
    return Result(image=out, metrics={"Weights (R/G/B)": weights, "Mean intensity": round(float(out.mean()), 3)},
                  label=f"Grayscale ({p['method']})")


# ------------------------------------------------------------------ binary
@operation(
    id="binary", category="intensity", title="Binary conversion",
    params=[p_select("method", "Threshold method", "otsu", [
        ("manual", "Manual threshold"), ("otsu", "Otsu (automatic)"), ("mean", "Mean intensity")]),
        p_int("threshold", "Threshold T (manual)", 128, 0, 255),
        p_bool("invert", "Invert result (object = black)", False)],
    info={"summary": "Turns a grayscale image into black (0) and white (255) pixels. Pixels brighter than the threshold become white. Otsu picks the T that best separates two intensity classes.",
          "formula": "g(x,y) = 255 if f(x,y) > T else 0      Otsu: T = argmax σ²_between(T)",
          "inputs": "Threshold method, T, invert", "outputs": "Binary image (values 0 / 255) and the histogram with T marked"})
def binary(img, p, ctx):
    gray = to_gray(img)
    if p["method"] == "manual":
        t = float(p["threshold"])
    elif p["method"] == "otsu":
        t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        t = float(gray.mean())
    out = np.where(gray > t, 255, 0).astype(np.uint8)
    if p["invert"]:
        out = 255 - out
    white = float((out == 255).mean() * 100)
    return Result(
        image=out,
        panels=[{"title": "Histogram with threshold", "image": plotting.histogram_chart(gray, "Where the threshold cuts", vline=t)}],
        metrics={"Threshold T": round(t, 3), "White pixels": f"{white:.2f} %", "Black pixels": f"{100 - white:.2f} %"},
        label=f"Binary ({p['method']}, T={t:.0f})")


# ------------------------------------------------------------------ negative
@operation(
    id="negative", category="intensity", title="Image negative",
    info={"summary": "Reverses the intensity scale: dark becomes bright and bright becomes dark. Useful for revealing white detail inside dark regions.",
          "formula": "g(x,y) = (L − 1) − f(x,y) = 255 − f(x,y)",
          "inputs": "None", "outputs": "Negative image (same size and type)"})
def negative(img, p, ctx):
    return Result(image=255 - img, label="Negative")      # uint8 arithmetic: 255 - v never underflows


# ------------------------------------------------------------------ RGB channels
@operation(
    id="rgb_channels", category="intensity", title="RGB channel viewer", mode="analysis",
    info={"summary": "Splits a colour image into its Red, Green and Blue planes. Each plane is shown as an intensity image (bright = strong colour) and as the colour it contributes.",
          "formula": "f(x,y) = [R(x,y), G(x,y), B(x,y)]",
          "inputs": "None", "outputs": "Six previews: three intensity planes + three tinted colour planes"})
def rgb_channels(img, p, ctx):
    if img.ndim == 2:
        return Result(message="This is a single-channel image, so there is only one plane.",
                      panels=[{"title": "Gray channel", "image": img}])
    panels, tinted = [], []
    for i, (name, rgb) in enumerate((("Red", (1, 0, 0)), ("Green", (0, 1, 0)), ("Blue", (0, 0, 1)))):
        plane = np.ascontiguousarray(img[:, :, i])
        panels.append({"title": f"{name} channel (intensity)", "image": plane,
                       "caption": f"mean {plane.mean():.1f}"})
        t = np.zeros_like(img)
        t[:, :, i] = plane
        tinted.append({"title": f"{name} channel (color)", "image": t})
    return Result(panels=panels + tinted)


@operation(
    id="extract_channel", category="intensity", title="Extract one channel",
    params=[p_select("channel", "Channel", "R", [("R", "Red"), ("G", "Green"), ("B", "Blue")])],
    info={"summary": "Keeps a single colour plane and makes it the working image (grayscale).",
          "formula": "g(x,y) = C(x,y),  C ∈ {R, G, B}", "inputs": "Channel", "outputs": "Grayscale image of that plane"})
def extract_channel(img, p, ctx):
    if img.ndim == 2:
        return Result(image=img.copy(), message="Image is already single-channel.", label="Channel (no change)")
    idx = "RGB".index(p["channel"])
    return Result(image=np.ascontiguousarray(img[:, :, idx]), label=f"{p['channel']} channel")


# ------------------------------------------------------------------ colormap
CV_COLORMAPS = {
    "jet": cv2.COLORMAP_JET, "hot": cv2.COLORMAP_HOT, "viridis": cv2.COLORMAP_VIRIDIS,
    "turbo": cv2.COLORMAP_TURBO, "inferno": cv2.COLORMAP_INFERNO, "bone": cv2.COLORMAP_BONE,
    "ocean": cv2.COLORMAP_OCEAN, "rainbow": cv2.COLORMAP_RAINBOW, "cool": cv2.COLORMAP_COOL,
    "hsv": cv2.COLORMAP_HSV,
}


def _apply_colormap(gray, name):
    return cv2.cvtColor(cv2.applyColorMap(gray, CV_COLORMAPS[name]), cv2.COLOR_BGR2RGB)


@operation(
    id="colormap", category="intensity", title="Colormap (pseudo-color)",
    params=[p_select("name", "Palette", "jet", [(k, k.title()) for k in CV_COLORMAPS])],
    info={"summary": "Maps each gray level (0-255) to a colour using a lookup table. Differences that are hard to see in gray become obvious in colour. The image is first converted to grayscale if needed.",
          "formula": "g(x,y) = LUT[ f(x,y) ]   where LUT has 256 RGB entries",
          "inputs": "Palette name", "outputs": "Pseudo-coloured RGB image and the palette strip"})
def colormap(img, p, ctx):
    gray = to_gray(img)
    out = _apply_colormap(gray, p["name"])
    strip = _apply_colormap(np.tile(np.arange(256, dtype=np.uint8), (24, 1)), p["name"])
    return Result(image=out, panels=[{"title": f"Palette: {p['name']} (0 → 255)", "image": strip}],
                  label=f"Colormap {p['name']}")


# ------------------------------------------------------------------ indexed / palette
@operation(
    id="indexed_palette", category="intensity", title="Indexed image (palette)",
    params=[p_int("colors", "Number of palette colors", 8, 2, 256),
            p_select("method", "Palette builder", "mediancut", [("mediancut", "Median cut"), ("kmeans", "K-Means")])],
    info={"summary": "An indexed image stores one small integer (an index) per pixel plus a palette table that says which RGB colour each index means. This builds that palette and shows both parts.",
          "formula": "pixel(x,y) = palette[ index(x,y) ]",
          "inputs": "Palette size, builder", "outputs": "Index map, palette table with pixel counts, re-coloured image"})
def indexed_palette(img, p, ctx):
    rgb = to_rgb(img)
    n = p["colors"]
    if p["method"] == "mediancut":
        q = Image.fromarray(rgb).quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        index = np.array(q)
        pal = np.array(q.getpalette()[: 3 * n], dtype=np.uint8).reshape(-1, 3)
    else:
        data = rgb.reshape(-1, 3).astype(np.float32)
        small = data[:: max(1, len(data) // 60000)]          # fit on a sample for speed
        cv2.setRNGSeed(0)
        _, _, centers = cv2.kmeans(small, n, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                                   3, cv2.KMEANS_PP_CENTERS)
        pal = clip_uint8(centers)
        d = ((data[:, None, :] - pal[None, :, :].astype(np.float32)) ** 2).sum(axis=2)
        index = d.argmin(axis=1).reshape(rgb.shape[:2]).astype(np.uint8)
    n_used = len(pal)
    out = pal[index]
    counts = np.bincount(index.ravel(), minlength=n_used)
    rows = [[i, int(pal[i, 0]), int(pal[i, 1]), int(pal[i, 2]), "#%02x%02x%02x" % tuple(pal[i]),
             int(counts[i]), f"{counts[i] / index.size * 100:.2f} %"] for i in range(min(n_used, 64))]
    swatch_w = max(1, 512 // n_used)
    swatches = np.repeat(pal[None, :, :], 30, axis=0).repeat(swatch_w, axis=1)
    scale = 255 // max(1, n_used - 1)
    return Result(
        image=out,
        panels=[{"title": "Index map (each gray level = one palette index)", "image": clip_uint8(index.astype(np.float64) * scale)},
                {"title": "Palette", "image": swatches}],
        tables=[{"title": "Palette table" + (" (first 64 rows)" if n_used > 64 else ""),
                 "columns": ["Index", "R", "G", "B", "Hex", "Pixels", "Share"], "rows": rows}],
        metrics={"Palette entries": n_used}, label=f"Indexed ({n_used} colors)")


# ------------------------------------------------------------------ local contrast map
@operation(
    id="local_contrast", category="intensity", title="Local contrast map",
    params=[p_select("mode", "Measure", "std", [("std", "Local standard deviation"), ("michelson", "Local Michelson contrast")]),
            p_int("window", "Window size (odd)", 9, 3, 51, step=2),
            p_select("colored", "Display", "gray", [("gray", "Grayscale"), ("hot", "Hot colormap")])],
    info={"summary": "Measures how much the intensity varies inside a small window around every pixel. Bright areas of the map are textured / high-contrast, dark areas are flat.",
          "formula": "σ(x,y) = sqrt( E[f²] − (E[f])² ) over the window      Michelson = (f_max − f_min) / (f_max + f_min)",
          "inputs": "Measure, window size", "outputs": "Contrast map (stretched to 0-255 for display)"})
def local_contrast(img, p, ctx):
    k = p["window"] | 1                                       # force odd
    g = to_gray(img).astype(np.float32)
    if p["mode"] == "std":
        mean = cv2.boxFilter(g, -1, (k, k), borderType=cv2.BORDER_REFLECT)
        sq = cv2.boxFilter(g * g, -1, (k, k), borderType=cv2.BORDER_REFLECT)
        cmap = np.sqrt(np.maximum(sq - mean * mean, 0))
    else:
        kernel = np.ones((k, k), np.uint8)
        mx = cv2.dilate(g, kernel).astype(np.float32)
        mn = cv2.erode(g, kernel).astype(np.float32)
        cmap = (mx - mn) / (mx + mn + 1e-6)
    out = normalize_uint8(cmap)
    if p["colored"] == "hot":
        out = _apply_colormap(out, "hot")
    return Result(image=out, metrics={"Mean local contrast": round(float(cmap.mean()), 4),
                                      "Max local contrast": round(float(cmap.max()), 4)},
                  label=f"Local contrast ({p['mode']}, {k}x{k})")


# ------------------------------------------------------------------ brightness / contrast (alpha, beta)
@operation(
    id="brightness_contrast", category="intensity", title="Brightness & contrast (α, β)",
    params=[p_float("alpha", "α  (contrast gain)", 1.0, 0.0, 5.0, step=0.05),
            p_int("beta", "β  (brightness offset)", 0, -255, 255)],
    info={"summary": "The lab's linear point operation. α > 1 spreads the intensities (more contrast), α < 1 compresses them; β > 0 brightens and β < 0 darkens. Results are clipped to 0-255.",
          "formula": "g(x,y) = clip( α·f(x,y) + β , 0, 255 )",
          "inputs": "α, β", "outputs": "Adjusted image (same size/type)"})
def brightness_contrast(img, p, ctx):
    out = clip_uint8(img.astype(np.float32) * p["alpha"] + p["beta"])
    return Result(image=out, label=f"α={p['alpha']:g}, β={p['beta']}")


# ------------------------------------------------------------------ colour spaces
def rgb_to_hsi(rgb: np.ndarray):
    """RGB -> HSI exactly as in the lab slides (H in degrees, S and I in 0..1)."""
    f = rgb.astype(np.float64) / 255.0
    R, G, B = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    I = (R + G + B) / 3.0
    total = R + G + B
    nonzero = total != 0
    S = np.zeros_like(I)
    S[nonzero] = 1 - 3 * np.minimum(np.minimum(R, G), B)[nonzero] / total[nonzero]
    num = 0.5 * ((R - G) + (R - B))
    den = np.maximum(np.sqrt((R - G) ** 2 + (R - B) * (G - B)), 1e-8)
    theta = np.arccos(np.clip(num / den, -1, 1))
    H = np.degrees(np.where(B <= G, theta, 2 * np.pi - theta))
    H[~nonzero] = 0
    return H, S, I


@operation(
    id="color_spaces", category="intensity", title="Color space viewer", mode="analysis",
    params=[p_select("space", "Color space", "hsv", [
        ("hsv", "HSV (Hue, Saturation, Value)"), ("hsi", "HSI (Hue, Saturation, Intensity)"),
        ("lab", "CIE L*a*b*"), ("ycrcb", "YCrCb")])],
    info={"summary": "Shows the image in other colour models. HSV/HSI separate colour (hue) from strength (saturation) and brightness; Lab separates lightness from two colour axes; YCrCb separates luma from chroma.",
          "formula": "HSI: I=(R+G+B)/3,  S=1−3·min(R,G,B)/(R+G+B),  H=θ if B≤G else 360°−θ,  θ=cos⁻¹{ ½[(R−G)+(R−B)] / √[(R−G)²+(R−B)(G−B)] }",
          "inputs": "Color space", "outputs": "Each channel as a separate gray preview"})
def color_spaces(img, p, ctx):
    if img.ndim == 2:
        return Result(message="Color space conversion needs a colour (RGB) image.", panels=[{"title": "Gray", "image": img}])
    sp = p["space"]
    if sp == "hsi":
        H, S, I = rgb_to_hsi(img)
        chans = [("Hue (0-360°)", normalize_uint8(H)), ("Saturation", clip_uint8(S * 255)), ("Intensity", clip_uint8(I * 255))]
    else:
        code, names = {"hsv": (cv2.COLOR_RGB2HSV, ("Hue (OpenCV 0-179)", "Saturation", "Value")),
                       "lab": (cv2.COLOR_RGB2LAB, ("L* lightness", "a* (green-red)", "b* (blue-yellow)")),
                       "ycrcb": (cv2.COLOR_RGB2YCrCb, ("Y (luma)", "Cr (red chroma)", "Cb (blue chroma)"))}[sp]
        conv = cv2.cvtColor(img, code)
        chans = [(names[i], np.ascontiguousarray(conv[:, :, i])) for i in range(3)]
    return Result(panels=[{"title": n, "image": a} for n, a in chans])
