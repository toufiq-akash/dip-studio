"""Safe image decoding. Uploaded files are only ever *decoded as pixels* - never executed."""
import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..config import Config

Image.MAX_IMAGE_PIXELS = Config.MAX_PIXELS     # Pillow raises on larger images

# Bits per pixel of the *source* file for common Pillow modes
BITS_PER_PIXEL = {"1": 1, "L": 8, "P": 8, "LA": 16, "RGB": 24, "RGBA": 32,
                  "CMYK": 32, "I;16": 16, "I": 32, "F": 32, "YCbCr": 24, "HSV": 24}


class ImageError(ValueError):
    """A problem with the uploaded image (shown to the user as-is)."""


def decode_upload(data: bytes, filename: str = "image"):
    """
    Decode bytes -> (array, meta).

    array : uint8, (H, W) for grayscale/binary or (H, W, 3) RGB
    meta  : facts about the *uploaded file* (format, mode, file size, ...)
    """
    if not data:
        raise ImageError("The uploaded file is empty.")
    if len(data) > Config.MAX_UPLOAD_BYTES:
        raise ImageError(f"File is too large (limit {Config.MAX_UPLOAD_BYTES // 1024 // 1024} MB).")

    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()                                   # cheap integrity check
        img = Image.open(io.BytesIO(data))               # verify() invalidates, so re-open
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ImageError("This file is not a valid or supported image.")

    if img.format not in Config.ALLOWED_FORMATS:
        raise ImageError(f"Unsupported format '{img.format}'. Use PNG, JPEG, BMP, TIFF, GIF or WEBP.")

    src_format, src_mode = img.format, img.mode
    orig_w, orig_h = img.size
    notes = []

    try:
        if getattr(img, "n_frames", 1) > 1:
            img.seek(0)
            notes.append("Animated image: only the first frame is used.")
        img.load()
    except Exception:
        raise ImageError("The image data is corrupted and could not be decoded.")

    transposed = ImageOps.exif_transpose(img)            # fix phone-camera rotation
    if transposed is not None and transposed.size != img.size:
        notes.append("Orientation corrected from EXIF data.")
    img = transposed or img

    palette_size = None
    has_alpha = src_mode in ("RGBA", "LA", "PA") or "transparency" in img.info
    if src_mode == "P":
        palette_size = len(img.getcolors(maxcolors=256) or [])
    if has_alpha:
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba).convert("RGB")
        notes.append("Transparency was flattened onto a white background.")
    elif src_mode == "P":
        img = img.convert("RGB")
    elif src_mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.array(img, dtype=np.float64)
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8), "L")
        notes.append(f"{src_mode} data was scaled to 8 bits for processing.")
    elif src_mode == "1":
        img = img.convert("L")
    elif src_mode not in ("L", "RGB"):
        img = img.convert("RGB")

    arr = np.array(img)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)

    downscaled_from = None
    h, w = arr.shape[:2]
    if max(h, w) > Config.MAX_WORKING_DIM:
        scale = Config.MAX_WORKING_DIM / max(h, w)
        arr = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        downscaled_from = [w, h]
        notes.append(f"Large image ({w}x{h}) was down-scaled to {arr.shape[1]}x{arr.shape[0]} for fast processing.")

    meta = {
        "filename": (filename or "image")[:120],
        "format": src_format,
        "source_mode": src_mode,
        "source_bits_per_pixel": BITS_PER_PIXEL.get(src_mode, 8 * (1 if arr.ndim == 2 else 3)),
        "file_size_bytes": len(data),
        "source_width": orig_w,
        "source_height": orig_h,
        "palette_colors": palette_size,
        "downscaled_from": downscaled_from,
        "notes": notes,
    }
    return arr, meta


def encode_image(img: np.ndarray, fmt: str = "png"):
    """array -> (bytes, mimetype, extension) for downloads."""
    fmt = fmt.lower()
    pil = Image.fromarray(img)
    buf = io.BytesIO()
    if fmt in ("jpg", "jpeg"):
        pil.save(buf, format="JPEG", quality=95)
        return buf.getvalue(), "image/jpeg", "jpg"
    if fmt == "bmp":
        pil.save(buf, format="BMP")
        return buf.getvalue(), "image/bmp", "bmp"
    if fmt in ("tif", "tiff"):
        pil.save(buf, format="TIFF")
        return buf.getvalue(), "image/tiff", "tiff"
    if fmt == "webp":
        pil.save(buf, format="WEBP", lossless=True)
        return buf.getvalue(), "image/webp", "webp"
    pil.save(buf, format="PNG")
    return buf.getvalue(), "image/png", "png"
