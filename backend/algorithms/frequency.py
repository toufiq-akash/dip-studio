"""
Module 12 (frequency-domain filtering) and Module 16 (DFT engine).

Centre convention: F = fftshift(fft2(f)) puts the zero frequency (DC) at index (M//2, N//2); D(u,v) is the distance
from that centre in frequency samples. Filtering is  g = real( ifft2( ifftshift( F · H ) ) ).
The "definition" DFT used for teaching is the matrix form  F = W_M · f · W_N  with  W[k,n] = exp(−j2πkn/N).
"""
import cv2
import numpy as np

from ..config import Config
from ..registry import ParamError, Result, operation, p_bool, p_float, p_int, p_select
from ..services import plotting
from ..utils.imaging import clip_uint8, normalize_uint8, to_gray


# ------------------------------------------------------------------ transforms
def dft_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n)


def dft2_definition(f: np.ndarray) -> np.ndarray:
    """2-D DFT straight from the definition (separable matrix form) - O(N³)."""
    return dft_matrix(f.shape[0]) @ f.astype(np.complex128) @ dft_matrix(f.shape[1])


def idft2_definition(F: np.ndarray) -> np.ndarray:
    m, n = F.shape
    return (np.conj(dft_matrix(m)) @ F @ np.conj(dft_matrix(n))) / (m * n)


def dft1_definition(x: np.ndarray) -> np.ndarray:
    return dft_matrix(len(x)) @ np.asarray(x, dtype=np.complex128)


def idft1_definition(X: np.ndarray) -> np.ndarray:
    return (np.conj(dft_matrix(len(X))) @ np.asarray(X, dtype=np.complex128)) / len(X)


def centered_spectrum(g: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(g.astype(np.float64)))


def log_spectrum_image(F: np.ndarray) -> np.ndarray:
    return normalize_uint8(np.log1p(np.abs(F)))


def distance_grid(h: int, w: int) -> np.ndarray:
    u = np.arange(h) - h // 2
    v = np.arange(w) - w // 2
    return np.hypot(u[:, None], v[None, :])


# ------------------------------------------------------------------ filter masks
def build_mask(kind: str, shape: str, size_hw, d0: float, order: int = 2, width: float = 20.0) -> np.ndarray:
    """H(u,v) for lowpass / highpass / bandreject / bandpass with ideal / butterworth / gaussian shapes."""
    D = distance_grid(*size_hw)
    if kind in ("lowpass", "highpass"):
        if shape == "ideal":
            lp = (D <= d0).astype(np.float64)
        elif shape == "butterworth":
            lp = 1.0 / (1.0 + (D / d0) ** (2 * order))
        else:
            lp = np.exp(-(D ** 2) / (2.0 * d0 ** 2))
        return lp if kind == "lowpass" else 1.0 - lp
    Ds = np.where(D == 0, 1e-9, D)
    if shape == "ideal":
        rej = np.where(np.abs(D - d0) <= width / 2.0, 0.0, 1.0)
    elif shape == "butterworth":
        rej = 1.0 / (1.0 + ((D * width) / (Ds ** 2 - d0 ** 2 + 1e-12 * np.sign(Ds ** 2 - d0 ** 2 + 1e-30))) ** (2 * order))
        rej = np.where(np.isclose(D, d0), 0.0, rej)
    else:
        rej = 1.0 - np.exp(-(((Ds ** 2 - d0 ** 2) / (Ds * width)) ** 2))
    return rej if kind == "bandreject" else 1.0 - rej


def filter_gray(g: np.ndarray, kind, shape, d0, order, width, pad=False):
    """Returns (filtered float image, spectrum F, mask H, filtered spectrum, padded?)"""
    h, w = g.shape
    f = g.astype(np.float64)
    if pad:
        f = np.pad(f, ((0, h), (0, w)))                          # zero padding to 2M × 2N avoids wrap-around
    F = np.fft.fftshift(np.fft.fft2(f))
    H = build_mask(kind, shape, f.shape, d0, order, width)
    G = F * H
    out = np.real(np.fft.ifft2(np.fft.ifftshift(G)))
    return out[:h, :w], F, H, G


FILTER_KINDS = [("lowpass", "Low-pass (blur, keeps low frequencies)"), ("highpass", "High-pass (edges, removes low frequencies)"),
                ("bandreject", "Band-reject (removes a ring of frequencies)"), ("bandpass", "Band-pass (keeps only a ring)")]
SHAPES = [("ideal", "Ideal (sharp cut-off, causes ringing)"), ("butterworth", "Butterworth (smooth, order n)"), ("gaussian", "Gaussian (no ringing)")]


@operation(
    id="freq_filter", category="frequency", title="Frequency-domain filters (ideal / Butterworth / Gaussian)",
    params=[p_select("kind", "Filter type", "lowpass", FILTER_KINDS), p_select("shape", "Shape", "gaussian", SHAPES),
            p_float("cutoff", "Cutoff D₀ / ring radius C₀ (frequency samples)", 30.0, 1.0, 1500.0, step=1.0, help="Distance from the spectrum centre. A good start is 5–15 % of the image half-size."),
            p_int("order", "Butterworth order n", 2, 1, 10), p_float("width", "Band width W (band filters)", 20.0, 1.0, 500.0, step=1.0),
            p_bool("pad", "Zero-pad to 2M×2N (prevents wrap-around; images ≤ 1 MP)", False),
            p_select("display", "Output scaling", "auto", [("auto", "Automatic"), ("clip", "Clip to 0–255"), ("normalize", "Stretch min–max")])],
    info={"summary": "Takes the 2-D Fourier transform, multiplies the centred spectrum by a filter mask H(u,v) and transforms back. Low-pass filters blur, high-pass filters keep edges/detail, band-reject filters delete a ring of frequencies (e.g. periodic noise), band-pass keeps only that ring. The ideal filter cuts sharply and 'rings'; Butterworth is smoother (higher order = sharper); Gaussian has no ringing.",
          "formula": "G(u,v) = H(u,v)·F(u,v)      g = Re{ IDFT[G] }\nIdeal LP: H=1 if D≤D₀ else 0      Butterworth LP: H=1/(1+(D/D₀)^{2n})      Gaussian LP: H=exp(−D²/2D₀²)\nHigh-pass: H_HP = 1 − H_LP      Band-reject (Gaussian): H = 1 − exp(−[(D²−C₀²)/(D·W)]²)      Band-pass = 1 − band-reject",
          "inputs": "Filter type and shape, cutoff D₀, Butterworth order, band width, padding", "outputs": "Filtered image, log spectrum, filter mask, filtered spectrum, % of spectrum energy kept"})
def freq_filter(img, p, ctx):
    g = to_gray(img)
    h, w = g.shape
    pad = p["pad"] and h * w <= Config.MAX_PIXELS_HEAVY
    msg = "Zero-padding was skipped because the image is larger than 1 megapixel." if p["pad"] and not pad else ""
    chans = [img] if img.ndim == 2 else [np.ascontiguousarray(img[:, :, c]) for c in range(3)]
    outs = []
    for ch in chans:
        o, *_ = filter_gray(ch, p["kind"], p["shape"], p["cutoff"], p["order"], p["width"], pad)
        outs.append(o)
    raw = outs[0] if img.ndim == 2 else np.dstack(outs)
    mode = p["display"] if p["display"] != "auto" else ("clip" if p["kind"] in ("lowpass", "bandreject") else "normalize")
    out = clip_uint8(raw) if mode == "clip" else normalize_uint8(raw)
    _, F, H, G = filter_gray(g, p["kind"], p["shape"], p["cutoff"], p["order"], p["width"], pad)
    energy = float((np.abs(G) ** 2).sum() / max((np.abs(F) ** 2).sum(), 1e-12) * 100)
    fh, fw = F.shape
    mask_img = clip_uint8(H * 255)
    return Result(image=out, message=msg,
                  panels=[{"title": "Log-scaled centred spectrum |F|", "image": log_spectrum_image(F)}, {"title": "Filter mask H(u,v) (white = 1)", "image": mask_img},
                          {"title": "Filtered spectrum |H·F|", "image": log_spectrum_image(G)},
                          {"title": "Filter profile H(D) along the horizontal axis", "image": plotting.line_chart({"H": H[fh // 2, fw // 2:]}, "Cross-section of the mask", "Distance D from centre", "H", ylim=(-0.05, 1.05))}],
                  metrics={"Filter": f"{p['shape']} {p['kind']}", "D₀ (C₀)": p["cutoff"], "Spectrum size": f"{fw}×{fh}", "Energy kept": f"{energy:.2f} %", "Output scaling": mode},
                  label=f"{p['shape'].title()} {p['kind']} D0={p['cutoff']:g}")


# ------------------------------------------------------------------ Module 16
MAX_DEFINITION_SIDE = 128


@operation(
    id="dft_2d", category="frequency", title="2-D DFT engine (magnitude, phase, DC, inverse)", mode="analysis",
    params=[p_select("method", "Computation", "fft", [("fft", "Fast Fourier Transform (NumPy)"), ("definition", "From the definition: F = W·f·W (image reduced to ≤128 px)")])],
    info={"summary": "Computes the 2-D discrete Fourier transform, shows its magnitude (linear and log-scaled), phase and the DC component (the average brightness × number of pixels), and transforms back to verify the inverse numerically. Magnitude-only and phase-only reconstructions show that phase carries most of the structure of an image.",
          "formula": "F(u,v) = Σₓ Σᵧ f(x,y)·e^{−j2π(ux/M + vy/N)}      f(x,y) = (1/MN) Σᵤ Σᵥ F(u,v)·e^{+j2π(ux/M + vy/N)}\n|F| = √(Re² + Im²)     φ = atan2(Im, Re)     DC = F(0,0) = Σ f(x,y)",
          "inputs": "Computation method", "outputs": "Spatial image, spectra, phase, DC marker, inverse reconstruction, errors, Parseval check"})
def dft_2d(img, p, ctx):
    g = to_gray(img)
    note = ""
    if p["method"] == "definition":
        s = max(g.shape)
        if s > MAX_DEFINITION_SIDE:
            f = MAX_DEFINITION_SIDE / s
            g = cv2.resize(g, (max(1, int(g.shape[1] * f)), max(1, int(g.shape[0] * f))), interpolation=cv2.INTER_AREA)
            note = f"The definition-based DFT is O(N³), so the image was reduced to {g.shape[1]}×{g.shape[0]} for this analysis."
        F0 = dft2_definition(g)
        ref = np.fft.fft2(g.astype(float))
        agree = float(np.abs(F0 - ref).max())
        rec = np.real(idft2_definition(F0))
    else:
        F0 = np.fft.fft2(g.astype(np.float64))
        agree = None
        rec = np.real(np.fft.ifft2(F0))
    F = np.fft.fftshift(F0)
    mag, phase = np.abs(F), np.angle(F)
    h, w = g.shape
    dc = F0[0, 0]
    log_img = log_spectrum_image(F)
    marked = cv2.cvtColor(log_img, cv2.COLOR_GRAY2RGB)
    cv2.drawMarker(marked, (w // 2, h // 2), (255, 0, 0), cv2.MARKER_CROSS, max(10, min(h, w) // 8), 1)
    mag_only = np.real(np.fft.ifft2(np.fft.ifftshift(mag)))
    phase_only = np.real(np.fft.ifft2(np.fft.ifftshift(np.exp(1j * phase))))
    dc_only = np.full_like(g, int(round(g.mean())))
    parseval_lhs = float((g.astype(float) ** 2).sum())
    parseval_rhs = float((np.abs(F0) ** 2).sum() / (h * w))
    metrics = {"Size M×N": f"{h}×{w}", "DC F(0,0) = Σ f": f"{dc.real:.1f}", "DC / (M·N) = mean intensity": f"{dc.real / (h * w):.4f}  (image mean {g.mean():.4f})",
               "Max |f − IDFT(DFT(f))|": f"{np.abs(rec - g).max():.2e}", "Reconstruction exact (tol 1e-6)": bool(np.abs(rec - g).max() < 1e-6),
               "Parseval Σ|f|² = Σ|F|²/MN": f"{parseval_lhs:.1f} = {parseval_rhs:.1f}", "Largest |F| (DC)": f"{mag.max():.1f}"}
    if agree is not None:
        metrics["Max |DFT(definition) − FFT|"] = f"{agree:.2e}"
    return Result(message=note, metrics=metrics,
                  panels=[{"title": "Spatial domain f(x,y)", "image": g}, {"title": "Magnitude |F| (linear scale — only the DC dot is visible)", "image": normalize_uint8(mag)},
                          {"title": "Log-scaled magnitude log(1+|F|) with DC cross", "image": marked}, {"title": "Phase spectrum φ(u,v)", "image": normalize_uint8(phase)},
                          {"title": "DC-only reconstruction (mean intensity)", "image": dc_only}, {"title": "Inverse DFT (reconstruction)", "image": clip_uint8(rec)},
                          {"title": "Reconstruction from magnitude only (phase = 0)", "image": normalize_uint8(np.log1p(np.abs(mag_only)))}, {"title": "Reconstruction from phase only (|F| = 1)", "image": normalize_uint8(phase_only)}])


@operation(
    id="dft_1d", category="frequency", title="1-D DFT / inverse DFT", mode="analysis",
    params=[p_select("source", "Signal", "row", [("row", "A row of the image"), ("col", "A column of the image"), ("sines", "Sum of two sines"), ("square", "Square wave")]),
            p_int("index", "Row / column number", 0, 0, 100000), p_int("n", "Samples N (synthetic) / max samples (image)", 64, 8, 256),
            p_int("f1", "Sine 1 frequency (cycles per N)", 3, 1, 100), p_int("f2", "Sine 2 frequency (cycles per N)", 10, 1, 100)],
    info={"summary": "The one-dimensional DFT computed directly from its definition (a matrix of complex exponentials) and checked against the FFT. Shows magnitude, phase, the DC term X[0] = Σ x[n], and the inverse transform recovering the signal.",
          "formula": "X[k] = Σₙ x[n]·e^{−j2πkn/N}      x[n] = (1/N) Σₖ X[k]·e^{+j2πkn/N}      DC = X[0] = Σ x[n]",
          "inputs": "Signal source, length, frequencies", "outputs": "Signal, magnitude, phase, reconstruction, coefficient table, error figures"})
def dft_1d(img, p, ctx):
    g = to_gray(img)
    n = p["n"]
    if p["source"] in ("row", "col"):
        lim = g.shape[0] if p["source"] == "row" else g.shape[1]
        if p["index"] >= lim:
            raise ParamError(f"{p['source'].title()} {p['index']} does not exist (the image has {lim}).")
        x = (g[p["index"], :] if p["source"] == "row" else g[:, p["index"]]).astype(np.float64)
        x = x[: min(len(x), n)]
        title = f"{p['source']} {p['index']} (first {len(x)} samples)"
    else:
        t = np.arange(n)
        if p["source"] == "sines":
            x = 100 * np.sin(2 * np.pi * p["f1"] * t / n) + 50 * np.sin(2 * np.pi * p["f2"] * t / n)
        else:
            x = np.where((t * p["f1"] // n) % 2 == 0, 100.0, -100.0)
        title = "synthetic signal"
    N = len(x)
    X = dft1_definition(x)
    ref = np.fft.fft(x)
    rec = np.real(idft1_definition(X))
    k = np.arange(N)
    rows = [[int(i), f"{X[i].real:.3f}", f"{X[i].imag:.3f}", f"{abs(X[i]):.3f}", f"{np.angle(X[i]):.3f}"] for i in range(min(N, 16))]
    return Result(panels=[{"title": f"Signal x[n] and reconstruction ({title})", "image": plotting.line_chart({"x[n]": x, "IDFT(X)": rec}, "Time / space domain", "n", "value")},
                          {"title": "Magnitude |X[k]|", "image": plotting.stem_chart({"|X[k]|": np.abs(X)}, "Magnitude spectrum", "k", "|X|")},
                          {"title": "Phase ∠X[k]", "image": plotting.stem_chart({"phase (rad)": np.angle(X) * (np.abs(X) > 1e-6 * max(1, np.abs(X).max()))}, "Phase spectrum (small bins hidden)", "k", "rad")}],
                  tables=[{"title": "First coefficients", "columns": ["k", "Re", "Im", "|X|", "phase"], "rows": rows}],
                  metrics={"N": N, "DC X[0] = Σx": f"{X[0].real:.4f}", "Max |DFT − FFT|": f"{np.abs(X - ref).max():.2e}", "Max |x − IDFT(X)|": f"{np.abs(rec - x).max():.2e}",
                           "Parseval Σ|x|² = Σ|X|²/N": f"{(x ** 2).sum():.3f} = {(np.abs(X) ** 2).sum() / N:.3f}"})
