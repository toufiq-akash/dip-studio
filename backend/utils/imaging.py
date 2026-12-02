"""Small helpers shared by all algorithms.

Convention used everywhere in DIP Studio:
  * a working image is a uint8 NumPy array
  * grayscale  -> shape (H, W)
  * color      -> shape (H, W, 3) in **RGB** order (not OpenCV's BGR)
OpenCV functions that care about channel order are called with the right COLOR_RGB2* code.
"""
import base64
import io

import cv2
import numpy as np
from PIL import Image


def is_color(img: np.ndarray) -> bool:
    return img.ndim == 3


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB -> gray with OpenCV's weights (0.299 R + 0.587 G + 0.114 B), like the lab's BGR2GRAY."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return img
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def clip_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def normalize_uint8(arr: np.ndarray) -> np.ndarray:
    """Linearly stretch any array to 0..255 for display (constant arrays become 0)."""
    arr = np.asarray(arr, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)
    return ((arr - lo) / (hi - lo) * 255.0 + 0.5).astype(np.uint8)


def array_to_png_bytes(img: np.ndarray, compress_level: int = 3) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def to_data_uri(img_or_uri) -> str:
    """uint8 array -> 'data:image/png;base64,...' (strings are passed through)."""
    if isinstance(img_or_uri, str):
        return img_or_uri
    arr = np.asarray(img_or_uri)
    if arr.dtype != np.uint8:
        arr = normalize_uint8(arr)
    return "data:image/png;base64," + base64.b64encode(array_to_png_bytes(arr, 1)).decode()


def entropy_bits(gray: np.ndarray) -> float:
    """Shannon entropy H = -sum p*log2(p) of an 8-bit image, in bits per pixel."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def mse_psnr(a: np.ndarray, b: np.ndarray):
    """Mean squared error and PSNR (dB) between two uint8 images of equal shape."""
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float((d ** 2).mean())
    return mse, (float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)))


def fmt_psnr(p: float) -> str:
    return "∞ (identical)" if p == float("inf") else f"{p:.2f} dB"


def apply_on_luma(img: np.ndarray, fn):
    """Run a gray->gray function on the luminance (Y of YCrCb) of a colour image; colour is preserved."""
    if img.ndim == 2:
        return fn(img)
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycc[:, :, 0] = fn(np.ascontiguousarray(ycc[:, :, 0]))
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def apply_per_channel(img: np.ndarray, fn):
    """Run a gray->gray function on every channel independently."""
    if img.ndim == 2:
        return fn(img)
    return np.dstack([fn(np.ascontiguousarray(img[:, :, i])) for i in range(3)])


def parse_int_list(text: str):
    import re
    return [float(t) for t in re.split(r"[\s,;]+", text.strip()) if t]
