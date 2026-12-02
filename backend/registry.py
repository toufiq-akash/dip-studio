"""
Operation registry.

Every algorithm is written as an ordinary Python function and *registered* with
the @operation decorator, which records:
  - which sidebar category it belongs to
  - its parameters (name, type, range, default)  -> the web UI builds the form from this
  - a short educational description (summary / formula / inputs / outputs)

This means adding a new algorithm never requires touching the frontend.
"""
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


class ParamError(ValueError):
    """Raised when a user-supplied parameter is missing or invalid."""


@dataclass
class Result:
    """What an algorithm returns."""
    image: np.ndarray | None = None          # new working image (uint8, HxW or HxWx3 RGB)
    panels: list = field(default_factory=list)   # [{"title","image"(uint8 array or data-uri),"caption"}]
    metrics: dict = field(default_factory=dict)  # name -> value, shown as a key/value list
    tables: list = field(default_factory=list)   # [{"title","columns","rows"}]
    message: str = ""
    label: str = ""                          # text shown in the history list


@dataclass
class OperationSpec:
    id: str
    category: str
    title: str
    func: Callable
    params: list
    info: dict
    mode: str = "image"            # "image" = can be applied to the workspace, "analysis" = view only
    needs_reference: bool = False  # needs a second (reference) image, e.g. histogram matching
    live: bool = False             # UI re-runs the preview while a slider moves (e.g. gamma)

    def public(self):
        return {
            "id": self.id, "category": self.category, "title": self.title,
            "params": self.params, "info": self.info, "mode": self.mode,
            "needs_reference": self.needs_reference, "live": self.live, "module": MODULE_OF.get(self.id, ""),
        }


OPERATIONS: dict[str, OperationSpec] = {}
MODULE_OF: dict[str, str] = {}      # operation id -> "Module n · title" (filled in algorithms/__init__.py)

# Sidebar categories. "phase" tells the UI when planned categories will become active.
CATEGORIES = [
    {"id": "intensity", "title": "Intensity & Color", "phase": 3,
     "modules": ["Module 2: Intensity & Color Processing", "Module 15: Intensity Transformation Functions", "Lab extras: color spaces, brightness/contrast"]},
    {"id": "quantization", "title": "Quantization & Sampling", "phase": 4, "modules": ["Module 3: Quantization & Sampling"]},
    {"id": "interpolation", "title": "Interpolation", "phase": 5, "modules": ["Module 4: Interpolation & Resizing"]},
    {"id": "connectivity", "title": "Distance & Connectivity", "phase": 5, "modules": ["Module 5: Spatial Distance & Connectivity"]},
    {"id": "segmentation", "title": "Segmentation", "phase": 5,
     "modules": ["Module 6: Segmentation & Shape Analysis", "Lab extras: adaptive/Otsu, watershed, region growing, K-Means, morphology"]},
    {"id": "histogram", "title": "Histogram Laboratory", "phase": 4,
     "modules": ["Module 7: Histogram Analysis & Statistics", "Module 8: Histogram Modification & Equalization"]},
    {"id": "spatial", "title": "Spatial Filtering", "phase": 6,
     "modules": ["Module 9: Kernel Operations", "Module 10: Smoothing & Noise Reduction", "Module 11: Sharpening & Edge Enhancement"]},
    {"id": "frequency", "title": "Frequency Domain", "phase": 7, "modules": ["Module 12: Frequency Domain Filtering", "Module 16: DFT Engine"]},
    {"id": "wavelet", "title": "Wavelet Analysis", "phase": 8, "modules": ["Module 13: Haar Wavelet / Sub-bands"]},
    {"id": "fingerprint", "title": "Fingerprint Processing", "phase": 9, "modules": ["Module 14: Fingerprint Enhancement"]},
    {"id": "transforms", "title": "Image Transforms", "phase": 8,
     "modules": ["Module 17: Walsh & Hadamard", "Module 18: DCT & Compression", "Module 19: KLT / PCA", "Module 20: Geometric Transformations"]},
]


def operation(id: str, category: str, title: str, params=(), info=None,
              mode: str = "image", needs_reference: bool = False, live: bool = False):
    """Decorator that registers an algorithm."""
    def decorator(func):
        if id in OPERATIONS:
            raise RuntimeError(f"Duplicate operation id: {id}")
        OPERATIONS[id] = OperationSpec(
            id=id, category=category, title=title, func=func, params=list(params),
            info=info or {}, mode=mode, needs_reference=needs_reference, live=live)
        return func
    return decorator


# ---- parameter helpers (used inside @operation(params=[...])) -------------------

def p_int(name, label, default, minimum, maximum, step=1, help="", pick=None, group=None):
    """pick='x'|'y' + group='p1' lets the UI fill the field from a pixel clicked in the viewer."""
    d = {"name": name, "label": label, "type": "int", "default": default,
         "min": minimum, "max": maximum, "step": step, "help": help}
    if pick:
        d.update({"pick": pick, "group": group or "p1"})
    return d


def p_float(name, label, default, minimum, maximum, step=0.1, help=""):
    return {"name": name, "label": label, "type": "float", "default": default,
            "min": minimum, "max": maximum, "step": step, "help": help}


def p_select(name, label, default, options, help=""):
    return {"name": name, "label": label, "type": "select", "default": default,
            "options": [{"value": v, "label": l} for v, l in options], "help": help}


def p_bool(name, label, default=False, help=""):
    return {"name": name, "label": label, "type": "bool", "default": default, "help": help}


def p_text(name, label, default="", help="", placeholder="", multiline=False):
    return {"name": name, "label": label, "type": "text", "default": default,
            "help": help, "placeholder": placeholder, "multiline": multiline}


def clean_params(spec: OperationSpec, raw: dict) -> dict:
    """Validate and coerce user parameters. Missing values use the default."""
    raw = raw or {}
    out: dict[str, Any] = {}
    for p in spec.params:
        name, kind = p["name"], p["type"]
        value = raw.get(name, p["default"])
        try:
            if kind == "int":
                value = int(float(value))
            elif kind == "float":
                value = float(value)
            elif kind == "bool":
                value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "on", "yes")
            elif kind == "select":
                allowed = [o["value"] for o in p["options"]]
                if value not in allowed:
                    raise ParamError(f"'{p['label']}' must be one of: {', '.join(map(str, allowed))}")
            elif kind == "text":
                value = str(value)[:2000]
        except (TypeError, ValueError):
            raise ParamError(f"'{p['label']}' has an invalid value: {value!r}")
        if kind in ("int", "float"):
            if value != value:   # NaN
                raise ParamError(f"'{p['label']}' is not a number")
            if value < p["min"] or value > p["max"]:
                raise ParamError(f"'{p['label']}' must be between {p['min']} and {p['max']} (got {value})")
        out[name] = value
    return out
