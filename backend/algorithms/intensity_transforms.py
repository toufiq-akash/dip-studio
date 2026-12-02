"""
Module 15 - intensity transformation functions (point operations s = T(r)).
Every transformation is a 256-entry look-up table (LUT) applied to all channels, so the curve plotted is exactly what was applied.
Negative is in basic_processing.py; thresholding/contrast measures in other modules.
"""
import cv2
import numpy as np

from ..registry import ParamError, Result, operation, p_bool, p_float, p_int, p_select, p_text
from ..services import plotting
from ..utils.imaging import clip_uint8, fmt_psnr, mse_psnr, parse_int_list, to_gray

X = np.arange(256, dtype=np.float64)


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return clip_uint8(lut)[img]


def curve_panel(lut, title, extra=None, points=None):
    series = {"T(r)": lut, "identity": X}
    if extra:
        series.update(extra)
    uri = plotting.line_chart(series, title, "Input r", "Output s", figsize=(5, 4), ylim=(0, 260))
    return {"title": title, "image": uri}


def hist_panel(img, out):
    return {"title": "Histogram before / after", "image": plotting.histogram_compare(to_gray(img), to_gray(out), "Histogram before / after")}


@operation(
    id="log_transform", category="intensity", title="Logarithmic transformation",
    params=[p_select("c_mode", "Constant c", "auto", [("auto", "Automatic: c = 255 / log(1 + max)"), ("manual", "Manual")]), p_float("c", "Manual c", 40.0, 0.1, 255.0, step=0.5),
            p_select("kind", "Function", "log", [("log", "Log: s = c·log(1+r)  (expands dark values)"), ("inverse", "Inverse log: s = 255·(e^{r·k} − 1)/(e^{255·k} − 1)")])],
    info={"summary": "Maps a narrow band of dark values to a wide band of output values and compresses bright values. Useful for images whose interesting detail is in the shadows or for displaying wide-range data such as Fourier spectra.",
          "formula": "s = c · log(1 + r)       c = 255 / log(1 + r_max)", "inputs": "Constant c (auto/manual), variant", "outputs": "Transformed image, transfer curve, histograms"})
def log_transform(img, p, ctx):
    if p["kind"] == "log":
        c = 255.0 / np.log1p(max(float(img.max()), 1.0)) if p["c_mode"] == "auto" else p["c"]
        lut = c * np.log1p(X)
    else:
        k = np.log(256.0) / 255.0
        lut = 255.0 * (np.exp(X * k) - 1) / (np.exp(255 * k) - 1)
        c = k
    out = apply_lut(img, lut)
    return Result(image=out, panels=[curve_panel(np.clip(lut, 0, 255), "Log transfer curve"), hist_panel(img, out)], metrics={"c": round(float(c), 4)}, label="Log transform")


@operation(
    id="gamma_correction", category="intensity", title="Power-law (gamma) correction", live=True,
    params=[p_float("gamma", "Gamma γ  (drag the slider: the preview updates live)", 1.0, 0.1, 5.0, step=0.05), p_float("c", "Gain c", 1.0, 0.1, 2.0, step=0.05)],
    info={"summary": "γ < 1 brightens (expands dark values, like a log curve), γ > 1 darkens (expands bright values). γ = 1 leaves the image unchanged. Used to compensate for display response and to adjust overall brightness without clipping.",
          "formula": "s = 255 · c · (r/255)^γ", "inputs": "γ, c", "outputs": "Corrected image, curves for several γ, histograms"})
def gamma_correction(img, p, ctx):
    lut = 255.0 * p["c"] * (X / 255.0) ** p["gamma"]
    out = apply_lut(img, lut)
    extra = {f"γ={g}": 255.0 * (X / 255.0) ** g for g in (0.4, 2.5) if abs(g - p["gamma"]) > 1e-9}
    return Result(image=out, panels=[curve_panel(np.clip(lut, 0, 255), f"Gamma curve (γ = {p['gamma']:g})", extra), hist_panel(img, out)],
                  metrics={"γ": p["gamma"], "Mean intensity": f"{to_gray(img).mean():.1f} → {to_gray(out).mean():.1f}"}, label=f"Gamma {p['gamma']:g}")


def piecewise_lut(points):
    pts = sorted(points)
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    if len(set(xs)) != len(xs):
        raise ParamError("Two control points have the same input value r; each r may appear once.")
    if xs[0] > 0:
        xs, ys = [0.0] + xs, [0.0] + ys                  # implicit (0,0) and (255,255) anchors
    if xs[-1] < 255:
        xs, ys = xs + [255.0], ys + [255.0]
    return np.interp(X, xs, ys), list(zip(xs, ys))


def parse_points(text):
    pts = []
    for chunk in [c for c in text.replace("\n", ";").split(";") if c.strip()]:
        try:
            v = parse_int_list(chunk)
        except ValueError:
            raise ParamError("Control points must be numbers like: 0,0; 70,30; 180,220; 255,255")
        if len(v) != 2:
            raise ParamError(f"Each control point needs exactly two numbers 'r,s' (got '{chunk.strip()}').")
        if not (0 <= v[0] <= 255 and 0 <= v[1] <= 255):
            raise ParamError("Control point values must be between 0 and 255.")
        pts.append((v[0], v[1]))
    if len(pts) < 2:
        raise ParamError("Give at least two control points.")
    return pts


@operation(
    id="piecewise_linear", category="intensity", title="Piecewise-linear transformation",
    params=[p_text("points", "Control points (r,s ; r,s ; …)", "0,0; 70,30; 180,220; 255,255", help="Input r and output s, both 0–255. (0,0) and (255,255) are added if missing.", multiline=True)],
    info={"summary": "Draws the transfer curve through control points you choose and connects them with straight lines. This one tool can make contrast stretching, thresholding-like steps, inversion, or any custom tone curve.",
          "formula": "s = s₁ + (r − r₁)·(s₂ − s₁)/(r₂ − r₁)   between neighbouring control points (r₁,s₁), (r₂,s₂)", "inputs": "List of control points", "outputs": "Transformed image, transfer curve with the points, histograms"})
def piecewise_linear(img, p, ctx):
    lut, pts = piecewise_lut(parse_points(p["points"]))
    out = apply_lut(img, lut)
    return Result(image=out, panels=[curve_panel(lut, "Piecewise-linear curve"), hist_panel(img, out)],
                  tables=[{"title": "Control points used", "columns": ["r (input)", "s (output)"], "rows": [[f"{a:g}", f"{b:g}"] for a, b in pts]}], label="Piecewise-linear")


@operation(
    id="contrast_stretch_points", category="intensity", title="Contrast stretching (two control points)",
    params=[p_int("r1", "r₁", 70, 0, 254), p_int("s1", "s₁", 20, 0, 255), p_int("r2", "r₂", 180, 1, 255), p_int("s2", "s₂", 235, 0, 255)],
    info={"summary": "The classic contrast-stretching curve: pixels darker than r₁ are mapped toward s₁, those between r₁ and r₂ are stretched linearly onto [s₁, s₂], brighter ones are compressed. Choose s₁ < r₁ and s₂ > r₂ to increase contrast. (r₁,s₁) = (r₂,s₂) gives a threshold-like step.",
          "formula": "(0,0) → (r₁,s₁) → (r₂,s₂) → (255,255) joined by straight lines", "inputs": "r₁, s₁, r₂, s₂", "outputs": "Stretched image, curve, histograms"})
def contrast_stretch_points(img, p, ctx):
    if p["r1"] >= p["r2"]:
        raise ParamError("r₁ must be smaller than r₂.")
    lut, _ = piecewise_lut([(0, 0), (p["r1"], p["s1"]), (p["r2"], p["s2"]), (255, 255)])
    out = apply_lut(img, lut)
    return Result(image=out, panels=[curve_panel(lut, "Contrast-stretching curve"), hist_panel(img, out)], label="Contrast stretch (points)")


@operation(
    id="intensity_threshold", category="intensity", title="Grayscale thresholding transform",
    params=[p_int("t", "Threshold T", 128, 0, 255), p_select("mode", "Mode", "binary", [("binary", "Binary: r > T → 255, else 0"), ("tozero", "To-zero: keep r if r > T, else 0"), ("truncate", "Truncate: min(r, T)")])],
    info={"summary": "Threshold used as an intensity transformation (a step-shaped curve). Binary gives pure black/white; to-zero keeps the bright part untouched; truncate clips the highlights.",
          "formula": "Binary: s = 255·[r > T]      To-zero: s = r·[r > T]      Truncate: s = min(r, T)", "inputs": "T, mode", "outputs": "Transformed image, step curve"})
def intensity_threshold(img, p, ctx):
    t = p["t"]
    lut = {"binary": np.where(X > t, 255.0, 0.0), "tozero": np.where(X > t, X, 0.0), "truncate": np.minimum(X, t)}[p["mode"]]
    return Result(image=apply_lut(img, lut), panels=[curve_panel(lut, "Threshold curve")], label=f"Threshold {p['mode']} T={t}")


@operation(
    id="level_slicing", category="intensity", title="Intensity-level slicing",
    params=[p_int("low", "Range start A", 100, 0, 255), p_int("high", "Range end B", 180, 0, 255), p_int("highlight", "Value for pixels in [A, B]", 255, 0, 255),
            p_select("background", "Pixels outside the range", "retain", [("retain", "Retain original values (background kept)"), ("suppress", "Suppress to a constant")]),
            p_int("bg_value", "Suppressed value", 0, 0, 255)],
    info={"summary": "Highlights one band of gray levels (for example the intensities of a particular tissue or object). Outside the band the background is either kept as it was or flattened to a constant, giving the two classic variants of level slicing.",
          "formula": "s = highlight if A ≤ r ≤ B;   otherwise s = r (retain)  or  s = const (suppress)", "inputs": "A, B, highlight value, background handling", "outputs": "Sliced grayscale image, curve"})
def level_slicing(img, p, ctx):
    if p["low"] > p["high"]:
        raise ParamError("A must not be larger than B.")
    inside = (X >= p["low"]) & (X <= p["high"])
    outside = X if p["background"] == "retain" else np.full(256, float(p["bg_value"]))
    lut = np.where(inside, float(p["highlight"]), outside)
    g = to_gray(img)
    msg = "" if img.ndim == 2 else "Level slicing works on gray levels, so the colour image was converted to grayscale."
    return Result(image=apply_lut(g, lut), message=msg, panels=[curve_panel(lut, "Slicing curve")],
                  metrics={"Pixels in band": f"{float(((g >= p['low']) & (g <= p['high'])).mean() * 100):.2f} %"}, label=f"Level slice {p['low']}-{p['high']}")


def bit_plane(gray, k):
    return (gray >> k) & 1


@operation(
    id="bit_plane_slicing", category="intensity", title="Bit-plane slicing (Bit 0 – Bit 7)",
    params=[p_bool(f"bit{k}", f"Keep bit {k}" + (" (most significant)" if k == 7 else " (least significant)" if k == 0 else ""), True) for k in range(7, -1, -1)],
    info={"summary": "An 8-bit pixel is a sum of eight bits worth 128, 64, …, 1. The high bit planes contain the visible structure; the low planes look like noise. Untick planes to see what the image looks like without them. All eight planes of the grayscale image are shown.",
          "formula": "f = Σₖ bₖ·2ᵏ      plane k = (f >> k) & 1      reconstruction = Σ over kept planes bₖ·2ᵏ", "inputs": "Which bit planes to keep", "outputs": "All 8 bit planes, reconstructed image, PSNR"})
def bit_plane_slicing(img, p, ctx):
    g = to_gray(img)
    mask = sum((1 << k) for k in range(8) if p[f"bit{k}"])
    out = (img & mask).astype(np.uint8)
    panels = [{"title": f"Bit {k}  (weight {1 << k})", "image": (bit_plane(g, k) * 255).astype(np.uint8)} for k in range(7, -1, -1)]
    mse, ps = mse_psnr(img, out)
    return Result(image=out, panels=panels, metrics={"Bits kept": ", ".join(str(k) for k in range(7, -1, -1) if p[f"bit{k}"]) or "none", "Mask value": mask, "PSNR vs original": fmt_psnr(ps)},
                  label=f"Bit planes {mask:08b}")
