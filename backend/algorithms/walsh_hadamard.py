"""
Module 17 - Walsh and Hadamard transforms.

Hadamard (natural order) matrix by the recursion  H₂ₙ = [[Hₙ, Hₙ],[Hₙ, −Hₙ]],  H₁ = [1].
Walsh matrix = the same rows re-ordered by *sequency* (number of sign changes along the row).
Fast Walsh–Hadamard transform: log₂N butterfly stages that use only additions and subtractions.
"""
import numpy as np

from ..registry import ParamError, Result, operation, p_float, p_int, p_select, p_text
from ..services import plotting
from ..utils.imaging import clip_uint8, fmt_psnr, mse_psnr, normalize_uint8, parse_int_list, to_gray


def hadamard_matrix(n: int) -> np.ndarray:
    if n < 1 or n & (n - 1):
        raise ParamError(f"Hadamard/Walsh size must be a power of two (got {n}).")
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def sequency(row: np.ndarray) -> int:
    return int((np.diff(np.sign(row)) != 0).sum())


def walsh_order(n: int) -> np.ndarray:
    """Row permutation that sorts the Hadamard rows by increasing sequency."""
    h = hadamard_matrix(n)
    return np.argsort([sequency(r) for r in h], kind="stable")


def walsh_matrix(n: int) -> np.ndarray:
    return hadamard_matrix(n)[walsh_order(n)]


def fwht(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """Fast Walsh–Hadamard transform (natural order, unnormalised): additions/subtractions only."""
    a = np.moveaxis(np.asarray(a, dtype=np.float64), axis, -1).copy()
    n = a.shape[-1]
    if n & (n - 1):
        raise ParamError("FWHT length must be a power of two.")
    h = 1
    while h < n:
        a = a.reshape(a.shape[:-1] + (n // (2 * h), 2, h))
        x, y = a[..., 0, :], a[..., 1, :]
        a = np.stack([x + y, x - y], axis=-2).reshape(a.shape[:-3] + (n,))
        h *= 2
    return np.moveaxis(a, -1, axis)


def sequency_label(s: int, n: int) -> str:
    if s == 0:
        return "DC (constant)"
    third = n / 3
    band = "low" if s <= third else ("mid" if s <= 2 * third else "high")
    return f"{band} sequency, {'CAL (even → symmetric)' if s % 2 == 0 else 'SAL (odd → antisymmetric)'}"


def _pm_image(m: np.ndarray, scale: int = 10) -> np.ndarray:
    return np.kron(np.where(m > 0, 255, 0).astype(np.uint8), np.ones((scale, scale), np.uint8))


@operation(
    id="hadamard_walsh_matrix", category="transforms", title="Hadamard & Walsh matrices", mode="analysis",
    params=[p_select("n", "Order N", "8", [(str(2 ** k), f"H{2 ** k}") for k in range(1, 7)])],
    info={"summary": "Builds the Hadamard matrix recursively and the Walsh matrix by sorting its rows by sequency (number of sign changes, the 'frequency' of a square wave). Rows are orthogonal: H·Hᵀ = N·I. Even sequency rows are symmetric (CAL), odd ones antisymmetric (SAL).",
          "formula": "H₁=[1]   H₂ₙ=[[Hₙ,Hₙ],[Hₙ,−Hₙ]]   sequency = number of sign changes of a row   H·Hᵀ = N·I",
          "inputs": "Order N (power of two)", "outputs": "Matrix pictures (white = +1, black = −1), sequency table, orthogonality check"})
def hadamard_walsh_matrix(img, p, ctx):
    n = int(p["n"])
    H, order = hadamard_matrix(n), walsh_order(n)
    W = H[order]
    seq = [sequency(r) for r in H]
    rows = [[i, seq[i], int(np.where(order == i)[0][0]), sequency_label(seq[i], n), " ".join("+" if v > 0 else "−" for v in H[i])] for i in range(n)] if n <= 16 else \
           [[i, seq[i], int(np.where(order == i)[0][0]), sequency_label(seq[i], n), ""] for i in range(n)]
    sym_ok = all(np.allclose(W[k], W[k][::-1] if sequency(W[k]) % 2 == 0 else -W[k][::-1]) for k in range(n))
    return Result(panels=[{"title": f"Hadamard H{n} (natural order)", "image": _pm_image(H, max(2, 320 // n))},
                          {"title": f"Walsh W{n} (rows sorted by sequency)", "image": _pm_image(W, max(2, 320 // n))}],
                  tables=[{"title": "Rows: natural index → sequency → Walsh position", "columns": ["Hadamard row", "Sequency", "Walsh row", "Class", "Signs"], "rows": rows}],
                  metrics={"Order N": n, "H·Hᵀ = N·I": bool(np.allclose(H @ H.T, n * np.eye(n))), "Walsh sequencies are 0…N−1 in order": [sequency(r) for r in W] == list(range(n)),
                           "Even-sequency rows symmetric / odd antisymmetric": sym_ok})


@operation(
    id="walsh_1d", category="transforms", title="Walsh / Hadamard transform of a vector (forward & inverse)", mode="analysis",
    params=[p_text("values", "Vector (length a power of two)", "4 2 2 4 6 8 8 6", help="Numbers separated by space or comma, e.g. 8 values."),
            p_select("kind", "Transform", "hadamard", [("hadamard", "Hadamard (natural order)"), ("walsh", "Walsh (sequency order)")])],
    info={"summary": "Forward transform X = (1/N)·H·x, inverse x = H·X. The matrix product is compared with the fast Walsh–Hadamard algorithm, which needs only N·log₂N additions/subtractions instead of N² multiplications.",
          "formula": "X = (1/N) H x      x = H X      FWHT: stages of (a+b, a−b) pairs",
          "inputs": "Vector, transform type", "outputs": "Coefficients (matrix and fast algorithm), reconstruction, operation counts"})
def walsh_1d(img, p, ctx):
    try:
        x = np.array(parse_int_list(p["values"]))
    except ValueError:
        raise ParamError("The vector may only contain numbers.")
    n = len(x)
    if n < 2 or n > 1024 or n & (n - 1):
        raise ParamError(f"The vector length must be a power of two between 2 and 1024 (got {n}).")
    M = hadamard_matrix(n) if p["kind"] == "hadamard" else walsh_matrix(n)
    X = M @ x / n
    fast = fwht(x)
    fast = (fast if p["kind"] == "hadamard" else fast[walsh_order(n)]) / n
    rec = M @ X
    rows = [[i, f"{x[i]:g}", f"{X[i]:.4f}", f"{fast[i]:.4f}", f"{rec[i]:.4f}"] for i in range(n)]
    return Result(tables=[{"title": "Transform", "columns": ["i", "x[i]", "X[i] (matrix)", "X[i] (fast)", "Inverse"], "rows": rows}],
                  panels=[{"title": "Coefficients", "image": plotting.stem_chart({"X": X, "x": x}, f"{p['kind'].title()} coefficients vs input", "i", "")}],
                  metrics={"Max |matrix − fast|": f"{np.abs(X - fast).max():.2e}", "Max |x − inverse|": f"{np.abs(rec - x).max():.2e}",
                           "Operations (fast)": f"{n * int(np.log2(n))} additions/subtractions", "Operations (matrix)": f"{n * n} multiply-adds"})


@operation(
    id="walsh_hadamard_image", category="transforms", title="2-D Walsh / Hadamard transform of an image",
    params=[p_select("kind", "Transform", "hadamard", [("hadamard", "Hadamard"), ("walsh", "Walsh (sequency order)")]),
            p_select("block", "Block size N × N", "8", [(str(2 ** k), f"{2 ** k} × {2 ** k}") for k in range(2, 6)]),
            p_select("engine", "Algorithm", "fast", [("fast", "Fast Walsh–Hadamard (additions/subtractions)"), ("matrix", "Matrix multiplication")]),
            p_float("keep", "Coefficients to keep (% largest)", 100.0, 1.0, 100.0, step=1.0)],
    info={"summary": "The image is cut into N×N blocks and each block is transformed: F = H·f·H/N². Most of the energy of smooth blocks lands in a few low-sequency coefficients, so keeping only the largest coefficients and inverting gives a compressed approximation. At 100 % the reconstruction is exact.",
          "formula": "F = (1/N²)·H f H      f = H F H      (H symmetric, H·H = N·I)",
          "inputs": "Kind, block size, algorithm, % of coefficients kept", "outputs": "Coefficient map, reconstruction, error figures"})
def walsh_hadamard_image(img, p, ctx):
    n = int(p["block"])
    H = hadamard_matrix(n)
    perm = walsh_order(n) if p["kind"] == "walsh" else np.arange(n)

    def fwd(blocks):
        if p["engine"] == "fast":
            out = fwht(fwht(blocks, axis=-1), axis=-2)[..., perm, :][..., :, perm] / (n * n)
        else:
            M = H[perm]
            out = np.matmul(np.matmul(M, blocks), M.T) / (n * n)
        return out

    def inv(coef):
        if p["engine"] == "fast":
            full = np.empty_like(coef)
            full[..., perm[:, None], perm[None, :]] = coef                     # undo the sequency permutation
            return fwht(fwht(full, axis=-1), axis=-2)
        M = H[perm]
        return np.matmul(np.matmul(M.T, coef), M)

    def process(ch):
        h, w = ch.shape
        ph, pw = (-h) % n, (-w) % n
        a = np.pad(ch.astype(np.float64), ((0, ph), (0, pw)), mode="edge")
        blocks = a.reshape(a.shape[0] // n, n, a.shape[1] // n, n).transpose(0, 2, 1, 3)
        coef = fwd(blocks)
        kept = coef
        thr = 0.0
        if p["keep"] < 100:
            thr = np.percentile(np.abs(coef), 100 - p["keep"])
            kept = np.where(np.abs(coef) >= thr, coef, 0.0)
        rec = inv(kept).transpose(0, 2, 1, 3).reshape(a.shape)[:h, :w]
        cmap = coef.transpose(0, 2, 1, 3).reshape(a.shape)[:h, :w]
        return rec, cmap, coef, kept

    chans = [img] if img.ndim == 2 else [np.ascontiguousarray(img[:, :, c]) for c in range(3)]
    results = [process(c) for c in chans]
    rec = results[0][0] if img.ndim == 2 else np.dstack([r[0] for r in results])
    out = clip_uint8(rec)
    g = to_gray(img)
    _, cmap, coef, kept = process(g)
    energy = float((kept ** 2).sum() / max((coef ** 2).sum(), 1e-12) * 100)
    exact = float(np.abs(rec - img).max())
    mse, ps = mse_psnr(img, out)
    return Result(image=out, panels=[{"title": "Coefficient magnitudes (log scale, block layout; DC = top-left of each block)", "image": normalize_uint8(np.log1p(np.abs(cmap)))}],
                  metrics={"Block": f"{n}×{n}", "Algorithm": p["engine"], "Coefficients kept": f"{p['keep']:g} %", "Energy retained": f"{energy:.3f} %", "Max |error| (before rounding)": f"{exact:.2e}" if p["keep"] >= 100 else f"{exact:.1f}",
                           "PSNR": fmt_psnr(ps), "Operations per block row (fast / matrix)": f"{n * int(np.log2(n))} add-sub / {n * n} mult-add"}, label=f"{p['kind'].title()} {n}x{n} keep {p['keep']:g}%")
