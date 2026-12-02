"""Runs a registered operation safely and turns its Result into JSON-friendly data."""
import logging

import cv2
import numpy as np

from ..registry import OPERATIONS, ParamError, Result, clean_params
from ..utils.imaging import to_data_uri

log = logging.getLogger("dipstudio")
PANEL_MAX_SIDE = 1200      # panels are display-only, so very large ones are shrunk for transfer


class Context:
    """Extra inputs an algorithm may need besides the image (e.g. a reference image)."""

    def __init__(self, reference_loader=None):
        self._loader = reference_loader
        self._ref = None

    @property
    def reference(self):
        if self._ref is None and self._loader:
            self._ref = self._loader()
        if self._ref is None:
            raise ParamError("This operation needs a reference image. Upload one first.")
        return self._ref


def _json_safe(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    return v


def _panel(p):
    img = p["image"]
    if isinstance(img, np.ndarray):
        h, w = img.shape[:2]
        if max(h, w) > PANEL_MAX_SIDE:
            s = PANEL_MAX_SIDE / max(h, w)
            img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return {"title": p.get("title", ""), "caption": p.get("caption", ""), "image": to_data_uri(img)}


def validate_image(arr) -> np.ndarray:
    if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8:
        raise RuntimeError("Algorithm returned an invalid image (expected uint8).")
    if not (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 3)):
        raise RuntimeError("Algorithm returned an image with an unsupported shape.")
    return np.ascontiguousarray(arr)


def run_operation(op_id: str, raw_params: dict, img: np.ndarray, ctx: Context):
    """Returns (Result, cleaned_params). Raises ParamError for bad input."""
    spec = OPERATIONS.get(op_id)
    if spec is None:
        raise ParamError(f"Unknown operation '{op_id}'.")
    params = clean_params(spec, raw_params)
    result = spec.func(img, params, ctx)
    if not isinstance(result, Result):
        raise RuntimeError(f"Operation '{op_id}' returned an invalid result.")
    if result.image is not None:
        result.image = validate_image(result.image)
    return spec, result, params


def result_to_json(spec, result: Result) -> dict:
    return {
        "op": spec.id, "title": spec.title,
        "result_image": to_data_uri(result.image) if result.image is not None else None,
        "has_image": result.image is not None,
        "panels": [_panel(p) for p in result.panels],
        "metrics": _json_safe(result.metrics),
        "tables": _json_safe(result.tables),
        "message": result.message,
    }
