"""
Module 20 - geometric spatial transformations (scaling, rotation, translation, shearing, affine matrix),
plus the lab's crop / flip / rotate-90 (Image_Croping-2.py, with its hard-coded crop box replaced by parameters).

The transform is applied by *inverse mapping*: for every output pixel the matching source position is
computed with the inverse matrix and the value is interpolated there (so there are no holes).
"""
import cv2
import numpy as np

from ..registry import ParamError, Result, operation, p_float, p_int, p_select
from ..services import plotting
from .interpolation import METHODS, sample_points

MAX_OUTPUT_PIXELS = 12_000_000


def build_affine(w, h, sx, sy, angle, shx, shy, tx, ty, about="center"):
    """3×3 forward matrix: scale → shear → rotate (counter-clockwise on screen) → translate."""
    cx, cy = ((w - 1) / 2.0, (h - 1) / 2.0) if about == "center" else (0.0, 0.0)
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    T0 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1.0]])
    SH = np.array([[1, shx, 0], [shy, 1, 0], [0, 0, 1.0]])
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    T1 = np.array([[1, 0, cx + tx], [0, 1, cy + ty], [0, 0, 1.0]])
    return T1 @ R @ SH @ S @ T0


def warp(img, M, out_w, out_h, method="bilinear", fill=0, ox=0.0, oy=0.0):
    """Inverse-map every output pixel (x+ox, y+oy) through M⁻¹ and interpolate."""
    inv = np.linalg.inv(M)
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    xs, ys = xs + ox, ys + oy
    sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
    sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
    return sample_points(img, sy, sx, method, border="constant", fill=fill)


@operation(
    id="affine_transform", category="transforms", title="Affine transformation (scale/rotate/shear/translate)",
    params=[p_float("sx", "Scale X", 1.0, 0.1, 5.0, step=0.05), p_float("sy", "Scale Y", 1.0, 0.1, 5.0, step=0.05),
            p_float("angle", "Rotation (° counter-clockwise)", 30.0, -360.0, 360.0, step=1.0),
            p_float("shx", "Shear X (x += shx·y)", 0.0, -2.0, 2.0, step=0.05), p_float("shy", "Shear Y (y += shy·x)", 0.0, -2.0, 2.0, step=0.05),
            p_int("tx", "Translate X (px)", 0, -4000, 4000), p_int("ty", "Translate Y (px)", 0, -4000, 4000),
            p_select("about", "Rotate/scale about", "center", [("center", "Image centre"), ("origin", "Top-left corner (0,0)")]),
            p_select("canvas", "Output canvas", "same", [("same", "Same size as input"), ("expand", "Expand to fit everything")]),
            p_select("method", "Interpolation", "bilinear", METHODS), p_int("fill", "Background value", 0, 0, 255)],
    info={"summary": "Combines scaling, shearing, rotation and translation into one 3×3 homogeneous matrix. The matrix, its inverse and the mapping of the four image corners are listed, and a grid is transformed to show the geometry. Resampling uses the interpolation method you choose.",
          "formula": "[x′ y′ 1]ᵀ = T · R · Sh · S · [x y 1]ᵀ\nS=[[sx,0],[0,sy]]  Sh=[[1,shx],[shy,1]]  R=[[cosθ,sinθ],[−sinθ,cosθ]]   (pixel value by inverse mapping: f′(x′,y′)=f(M⁻¹[x′,y′]))",
          "inputs": "Scale, rotation, shear, translation, centre, canvas, interpolation", "outputs": "Transformed image, affine matrix, inverse matrix, corner mapping table, transformed grid"})
def affine_transform(img, p, ctx):
    h, w = img.shape[:2]
    M = build_affine(w, h, p["sx"], p["sy"], p["angle"], p["shx"], p["shy"], p["tx"], p["ty"], p["about"])
    corners = np.array([[-0.5, -0.5, 1], [w - 0.5, -0.5, 1], [w - 0.5, h - 0.5, 1], [-0.5, h - 0.5, 1]], dtype=float)
    moved = (M @ corners.T).T
    ox = oy = 0.0
    ow, oh = w, h
    if p["canvas"] == "expand":
        ox, oy = float(np.floor(moved[:, 0].min() + 0.5)), float(np.floor(moved[:, 1].min() + 0.5))
        ow = int(np.ceil(moved[:, 0].max() - moved[:, 0].min()))
        oh = int(np.ceil(moved[:, 1].max() - moved[:, 1].min()))
    if ow * oh > MAX_OUTPUT_PIXELS or ow < 1 or oh < 1:
        raise ParamError(f"Output canvas {ow}×{oh} is too large; reduce the scale or use 'same size'.")
    if abs(np.linalg.det(M[:2, :2])) < 1e-9:
        raise ParamError("This transformation collapses the image (determinant 0).")
    out = warp(img, M, ow, oh, p["method"], p["fill"], ox, oy)
    grid = np.full((h, w), 255, np.uint8)
    for gx in range(0, w, max(8, w // 16)):
        grid[:, gx:gx + 1] = 0
    for gy in range(0, h, max(8, h // 16)):
        grid[gy:gy + 1, :] = 0
    cv2.rectangle(grid, (0, 0), (w - 1, h - 1), 90, 2)
    g_out = warp(grid, M, ow, oh, "bilinear", 200, ox, oy)
    fmt = lambda m: [[f"{v:.4f}" for v in row] for row in m]
    names = ["top-left", "top-right", "bottom-right", "bottom-left"]
    rows = [[names[i], f"({corners[i, 0] + 0.5:.0f}, {corners[i, 1] + 0.5:.0f})", f"({moved[i, 0] - ox + 0.5:.1f}, {moved[i, 1] - oy + 0.5:.1f})"] for i in range(4)]
    return Result(image=out,
                  panels=[{"title": "Transformed grid (shows the geometry)", "image": g_out}],
                  tables=[{"title": "Forward affine matrix M", "columns": ["", "", ""], "rows": fmt(M)},
                          {"title": "Inverse matrix M⁻¹ (used for inverse mapping)", "columns": ["", "", ""], "rows": fmt(np.linalg.inv(M))},
                          {"title": "Coordinate mapping of the corners (x, y)", "columns": ["Corner", "Source", "Destination"], "rows": rows}],
                  metrics={"Output size": f"{ow}×{oh}", "Determinant (area scale)": round(float(np.linalg.det(M[:2, :2])), 4), "Interpolation": p["method"]},
                  label=f"Affine rot={p['angle']:g}° scale=({p['sx']:g},{p['sy']:g})")


@operation(
    id="crop", category="transforms", title="Crop",
    params=[p_int("x", "Left x", 0, 0, 100000, pick="x", group="c"), p_int("y", "Top y", 0, 0, 100000, pick="y", group="c"),
            p_int("width", "Width", 100, 1, 100000), p_int("height", "Height", 100, 1, 100000)],
    info={"summary": "Cuts out a rectangle (lab: cropped = img[100:350, 150:450], here with adjustable numbers). Tip: click the image, then press 'Use picked pixel' to fill the top-left corner.",
          "formula": "g(x,y) = f(x + x₀, y + y₀)", "inputs": "Top-left corner, width, height", "outputs": "Cropped image"})
def crop(img, p, ctx):
    h, w = img.shape[:2]
    if p["x"] >= w or p["y"] >= h:
        raise ParamError(f"The corner ({p['x']}, {p['y']}) is outside the {w}×{h} image.")
    x1, y1 = min(w, p["x"] + p["width"]), min(h, p["y"] + p["height"])
    return Result(image=np.ascontiguousarray(img[p["y"]:y1, p["x"]:x1]), metrics={"Result size": f"{x1 - p['x']}×{y1 - p['y']}"}, label="Crop")


@operation(
    id="flip_rotate", category="transforms", title="Flip / rotate 90°",
    params=[p_select("action", "Action", "flip_h", [("flip_h", "Flip horizontal"), ("flip_v", "Flip vertical"), ("flip_both", "Flip both"),
                                                     ("rot90cw", "Rotate 90° clockwise"), ("rot90ccw", "Rotate 90° counter-clockwise"), ("rot180", "Rotate 180°")])],
    info={"summary": "Lossless reorderings of pixels from the lab (cv2.flip, cv2.rotate).", "formula": "Flip H: g(x,y)=f(W−1−x, y)",
          "inputs": "Action", "outputs": "Reordered image"})
def flip_rotate(img, p, ctx):
    a = p["action"]
    out = {"flip_h": lambda: cv2.flip(img, 1), "flip_v": lambda: cv2.flip(img, 0), "flip_both": lambda: cv2.flip(img, -1),
           "rot90cw": lambda: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), "rot90ccw": lambda: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
           "rot180": lambda: cv2.rotate(img, cv2.ROTATE_180)}[a]()
    return Result(image=np.ascontiguousarray(out), label=a)
