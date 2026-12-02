"""Central settings. Everything can be overridden with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    # Where per-user working files (original + history) are kept
    SESSION_DIR = Path(os.environ.get("DIP_SESSION_DIR", BASE_DIR / "instance" / "sessions"))
    FRONTEND_DIR = BASE_DIR / "frontend"

    # Upload limits
    MAX_UPLOAD_BYTES = int(os.environ.get("DIP_MAX_UPLOAD_MB", 15)) * 1024 * 1024
    MAX_PIXELS = 50_000_000            # refuse decompression bombs
    MAX_WORKING_DIM = int(os.environ.get("DIP_MAX_DIM", 2000))   # larger images are down-scaled
    ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "TIFF", "GIF", "WEBP"}

    # Session / history
    HISTORY_LIMIT = 30                 # undo steps kept per session (original is always kept)
    SESSION_TTL_HOURS = 12

    # Safety limits for expensive algorithms (used from phase 7 onward)
    MAX_PIXELS_HEAVY = 1024 * 1024     # DFT / PCA style operations
