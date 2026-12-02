"""Module 1 - Image overview & metadata dashboard (not an 'operation': it describes the image)."""
from math import gcd

import numpy as np

from ..services import plotting
from ..utils.imaging import entropy_bits, to_gray


def detect_type(img: np.ndarray, source_mode: str | None = None) -> str:
    """Binary / Grayscale / RGB (True Color) / Indexed, judged from the pixel data.

    'Indexed' can only be known from the uploaded file (palette PNG/GIF/BMP), so it is
    reported only for the untouched original.
    """
    if source_mode == "P":
        return "Indexed"
    gray = img if img.ndim == 2 else (img[:, :, 0] if (img[:, :, 0] == img[:, :, 1]).all()
                                      and (img[:, :, 1] == img[:, :, 2]).all() else None)
    if gray is not None:
        values = np.unique(gray)
        if len(values) <= 2 and set(values.tolist()) <= {0, 1, 255}:
            return "Binary"
        return "Grayscale"
    return "RGB / True Color"


def describe_image(img: np.ndarray, meta: dict, is_original: bool) -> dict:
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else 3
    source_mode = meta.get("source_mode") if is_original else None
    img_type = detect_type(img, source_mode)

    pixels = w * h
    g = gcd(w, h)
    raw_working = pixels * channels                      # uint8 -> 1 byte per sample
    file_size = meta.get("file_size_bytes", 0) if is_original else None

    # raw memory of the file as it was stored (original dimensions, source bit depth)
    sw, sh = meta.get("source_width", w), meta.get("source_height", h)
    raw_source = sw * sh * meta.get("source_bits_per_pixel", 8 * channels) / 8

    gray = to_gray(img)
    ent_gray = entropy_bits(gray)
    entropies = {"Gray": round(ent_gray, 4)}
    if channels == 3:
        for i, name in enumerate("RGB"):
            entropies[name] = round(entropy_bits(np.ascontiguousarray(img[:, :, i])), 4)

    bit_depth = f"{8 * channels}-bit ({channels} channel{'s' if channels > 1 else ''} x 8 bits)"
    if img_type == "Binary":
        bit_depth = "1-bit logical (stored as 8-bit 0/255)"

    sections = {
        "Dimensions": {
            "Width": f"{w} px",
            "Height": f"{h} px",
            "Total pixels": f"{pixels:,}",
            "Megapixels": f"{pixels / 1e6:.3f} MP",
            "Aspect ratio": f"{w // g}:{h // g}  ({w / h:.3f})",
        },
        "Type & depth": {
            "Image type": img_type,
            "Channels": channels,
            "Color depth": bit_depth,
        },
        "Memory": {
            "Raw memory (working copy, uint8)": _fmt_bytes(raw_working),
            "Raw memory (as stored in source file)": _fmt_bytes(raw_source),
        },
        "Information content": {
            "Entropy (grayscale)": f"{ent_gray:.4f} bits/pixel",
            "Maximum possible (8-bit)": "8.0000 bits/pixel",
            "Redundancy": f"{(8 - ent_gray) / 8 * 100:.1f} %",
        },
    }
    if is_original and file_size:
        sections["Memory"]["Original file size (compressed)"] = _fmt_bytes(file_size)
        sections["Memory"]["Raw / file size ratio"] = f"{raw_source / file_size:.2f} : 1"
    if channels == 3:
        sections["Information content"]["Entropy R / G / B"] = " / ".join(f"{entropies[c]:.3f}" for c in "RGB")

    sections["Intensity statistics"] = {
        "Min / Max": f"{int(gray.min())} / {int(gray.max())}",
        "Mean": f"{gray.mean():.3f}",
        "Std deviation": f"{gray.std():.3f}",
    }

    info = {
        "type": img_type,
        "width": w, "height": h, "channels": channels,
        "sections": sections,
        "histogram": plotting.histogram_chart(gray, "Grayscale histogram"),
        "rgb_histogram": plotting.rgb_histogram_chart(img) if channels == 3 else None,
        "is_original": is_original,
        "source": {k: meta.get(k) for k in ("filename", "format", "source_mode", "palette_colors", "downscaled_from")},
        "notes": meta.get("notes", []),
        "entropy": ent_gray,
    }
    return info


def _fmt_bytes(n: float) -> str:
    if n < 1024:
        return f"{n:.0f} B"
    for unit in ("KB", "MB", "GB"):
        n /= 1024
        if n < 1024:
            return f"{n:.2f} {unit}"
    return f"{n:.2f} TB"
