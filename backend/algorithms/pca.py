"""
Module 19 - Karhunen–Loève transform (PCA) of image data.

Data vectors x_i are either non-overlapping p×p patches of the (luminance) image (d = p²) or the RGB value of every pixel (d = 3).
Steps, all written out: mean vector μ → covariance C = (1/(n−1)) Σ (x−μ)(x−μ)ᵀ → eigen-decomposition C = V Λ Vᵀ →
projection y = V_kᵀ(x−μ) → reconstruction x̂ = V_k y + μ.   (eigh is used for the eigen-solver.)
"""
import cv2
import numpy as np

from ..registry import Result, operation, p_int, p_select
from ..services import plotting
from ..utils.imaging import apply_on_luma, clip_uint8, fmt_psnr, mse_psnr, normalize_uint8, to_gray


def extract_patches(g: np.ndarray, p: int):
    h, w = (g.shape[0] // p) * p, (g.shape[1] // p) * p
    if h == 0 or w == 0:
        raise ValueError("Image is smaller than one patch.")
    X = g[:h, :w].astype(np.float64).reshape(h // p, p, w // p, p).transpose(0, 2, 1, 3).reshape(-1, p * p)
    return X, (h, w)


def assemble_patches(X: np.ndarray, p: int, hw, original: np.ndarray) -> np.ndarray:
    h, w = hw
    out = original.astype(np.float64).copy()
    out[:h, :w] = X.reshape(h // p, w // p, p, p).transpose(0, 2, 1, 3).reshape(h, w)
    return out


def klt(X: np.ndarray):
    """Returns mean, covariance, eigenvalues (descending), eigenvectors (columns)."""
    n = X.shape[0]
    mu = X.mean(axis=0)
    Xc = X - mu
    C = (Xc.T @ Xc) / max(n - 1, 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    return mu, C, np.maximum(vals[order], 0.0), vecs[:, order]


def to_heat(m: np.ndarray, scale: int) -> np.ndarray:
    img = cv2.applyColorMap(normalize_uint8(m), cv2.COLORMAP_VIRIDIS)
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


@operation(
    id="pca_klt", category="transforms", title="KLT / PCA dimensionality reduction",
    params=[p_select("mode", "Data vectors", "patches", [("patches", "Image patches (p × p blocks of the luminance)"), ("color", "Colour pixels (R, G, B vectors)")]),
            p_int("patch", "Patch size p (patch mode)", 8, 2, 16), p_int("k", "Components kept k", 8, 1, 256)],
    info={"summary": "The KLT finds the directions along which the data varies most (eigenvectors of the covariance matrix) and rotates the data onto them, which decorrelates the components. Keeping only the k components with the largest eigenvalues reduces dimension while keeping most of the variance; reconstruction uses those k components plus the mean. For patches the eigenvectors are 'eigen-patches' (the best linear basis for this image); for colour pixels the first component is roughly brightness.",
          "formula": "μ = (1/n) Σ xᵢ     C = (1/(n−1)) Σ (xᵢ−μ)(xᵢ−μ)ᵀ     C·vⱼ = λⱼ·vⱼ\ny = Vₖᵀ(x − μ)     x̂ = Vₖ·y + μ     explained variance = Σ₍ⱼ≤k₎ λⱼ / Σ λⱼ",
          "inputs": "Vector type, patch size, number of components k", "outputs": "Reconstruction, explained-variance chart, eigen-patches/components, covariance matrix, eigenvalue table, PSNR, decorrelation check"})
def pca_klt(img, p, ctx):
    info = {}
    notes = []

    def run_gray(g):
        pp = p["patch"]
        X, hw = extract_patches(g, pp)
        mu, C, vals, V = klt(X)
        d = X.shape[1]
        k = min(p["k"], d)
        if k < p["k"]:
            notes.append(f"k was reduced to {d}, the number of dimensions (p²) of a patch.")
        Y = (X - mu) @ V[:, :k]
        Xh = Y @ V[:, :k].T + mu
        info.update(mu=mu, C=C, vals=vals, V=V, k=k, d=d, n=X.shape[0], Yall=(X - mu) @ V, patches=True)
        return clip_uint8(assemble_patches(Xh, pp, hw, g))

    if p["mode"] == "color":
        if img.ndim == 2:
            return Result(message="Colour-pixel PCA needs a colour image. Use the patch mode for grayscale images.")
        X = img.reshape(-1, 3).astype(np.float64)
        mu, C, vals, V = klt(X)
        k = min(p["k"], 3)
        if k < p["k"]:
            notes.append("k was reduced to 3 (RGB has only 3 dimensions).")
        Yall = (X - mu) @ V
        out = clip_uint8((Yall[:, :k] @ V[:, :k].T + mu).reshape(img.shape))
        info.update(mu=mu, C=C, vals=vals, V=V, k=k, d=3, n=len(X), Yall=Yall, patches=False)
    else:
        if min(img.shape[:2]) < p["patch"]:
            from ..registry import ParamError
            raise ParamError(f"The image is smaller than one {p['patch']}×{p['patch']} patch.")
        out = apply_on_luma(img, run_gray)
    vals, V, k, d = info["vals"], info["V"], info["k"], info["d"]
    ratio = vals / max(vals.sum(), 1e-12)
    cum = np.cumsum(ratio)
    Yc = np.cov(info["Yall"].T) if d > 1 else np.array([[1.0]])
    off = float(np.abs(Yc - np.diag(np.diag(Yc))).max() / max(np.abs(np.diag(Yc)).max(), 1e-12))
    mse, ps = mse_psnr(img, out)
    panels = [{"title": "Explained variance per component (bars) and cumulative (red)", "image": plotting.bar_chart([str(i + 1) for i in range(min(d, 32))], ratio[:32] * 100, "Explained variance", "Component", "% of total variance", line=cum[:32])}]
    if info["patches"]:
        pp = p["patch"]
        shown = min(d, 16)
        tile = np.hstack([cv2.resize(normalize_uint8(V[:, j].reshape(pp, pp)), (pp * 6, pp * 6), interpolation=cv2.INTER_NEAREST) for j in range(shown)][:8])
        rows_img = [tile]
        if shown > 8:
            rows_img.append(np.hstack([cv2.resize(normalize_uint8(V[:, j].reshape(pp, pp)), (pp * 6, pp * 6), interpolation=cv2.INTER_NEAREST) for j in range(8, shown)] + [np.zeros((pp * 6, pp * 6 * (16 - shown)), np.uint8)] * (shown < 16)))
        panels.append({"title": f"First {shown} eigen-patches (principal directions, brightest = positive)", "image": np.vstack(rows_img)})
        panels.append({"title": "Mean patch μ", "image": cv2.resize(clip_uint8(info["mu"].reshape(pp, pp)), (pp * 8, pp * 8), interpolation=cv2.INTER_NEAREST)})
        panels.append({"title": f"Covariance matrix C ({d}×{d})", "image": to_heat(info["C"], max(2, 192 // d))})
    else:
        Yall = info["Yall"].reshape(img.shape)
        panels += [{"title": f"Principal component {j + 1} (λ = {vals[j]:.0f})", "image": normalize_uint8(Yall[:, :, j])} for j in range(3)]
        panels.append({"title": "Covariance matrix C (3×3)", "image": to_heat(info["C"], 40)})
    rows = [[j + 1, f"{vals[j]:.4f}", f"{ratio[j] * 100:.3f} %", f"{cum[j] * 100:.3f} %"] for j in range(min(d, 20))]
    return Result(image=out, panels=panels, message=" ".join(notes),
                  tables=[{"title": "Eigenvalues (largest first)" + (" — first 20" if d > 20 else ""), "columns": ["#", "Eigenvalue λ", "Explained variance", "Cumulative"], "rows": rows}],
                  metrics={"Vectors n": info["n"], "Dimension d": d, "Components kept k": k, "Variance retained": f"{cum[k - 1] * 100:.3f} %", "PSNR": fmt_psnr(ps), "MSE": round(mse, 3),
                           "Dimension reduction": f"{d} → {k}  ({k / d * 100:.1f} % of the data)", "Decorrelation: max |off-diagonal| / max diagonal of Cov(y)": f"{off:.1e}"},
                  label=f"KLT k={k}")
