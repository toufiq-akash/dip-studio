"""
Per-user working storage (original image + undo/redo history), kept on disk.

Layout:  instance/sessions/<session-id>/
            state.json   -> history list, current position, upload metadata
            h_0.png      -> the ORIGINAL (never modified, never deleted)
            h_1.png ...  -> each applied operation result
            reference.png-> optional second image (e.g. for histogram matching)
"""
import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import Config

SID_RE = re.compile(r"^[0-9a-f]{32}$")


class NoImage(Exception):
    pass


class SessionStore:
    def __init__(self, root: Path = None):
        self.root = Path(root or Config.SESSION_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.cleanup()

    # ---------- helpers ----------
    @staticmethod
    def valid_sid(sid) -> bool:
        return bool(sid) and bool(SID_RE.match(sid))

    def _dir(self, sid) -> Path:
        if not self.valid_sid(sid):
            raise NoImage()
        return self.root / sid

    def _read_state(self, sid) -> dict:
        path = self._dir(sid) / "state.json"
        if not path.exists():
            raise NoImage()
        return json.loads(path.read_text())

    def _write_state(self, sid, st):
        st["updated"] = time.time()
        (self._dir(sid) / "state.json").write_text(json.dumps(st))

    @staticmethod
    def _save_png(arr, path):
        Image.fromarray(arr).save(path, format="PNG", compress_level=1)

    @staticmethod
    def _load_png(path) -> np.ndarray:
        with Image.open(path) as im:
            return np.array(im)

    def cleanup(self):
        """Delete sessions that were not touched for SESSION_TTL_HOURS."""
        limit = time.time() - Config.SESSION_TTL_HOURS * 3600
        for d in self.root.iterdir():
            try:
                if d.is_dir() and d.stat().st_mtime < limit and SID_RE.match(d.name):
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    # ---------- lifecycle ----------
    def create(self, original: np.ndarray, meta: dict, sid: str = None) -> str:
        with self.lock:
            if sid and self.valid_sid(sid) and (self.root / sid).exists():
                shutil.rmtree(self.root / sid, ignore_errors=True)   # new upload replaces the old session
            else:
                sid = secrets.token_hex(16)
            (self.root / sid).mkdir(parents=True)
            self._save_png(original, self.root / sid / "h_0.png")
            st = {"meta": meta, "history": [{"file": "h_0.png", "label": "Original"}],
                  "pos": 0, "counter": 1, "version": 1, "has_reference": False}
            self._write_state(sid, st)
            return sid

    def destroy(self, sid):
        with self.lock:
            if self.valid_sid(sid):
                shutil.rmtree(self.root / sid, ignore_errors=True)

    # ---------- reading ----------
    def exists(self, sid) -> bool:
        try:
            self._read_state(sid)
            return True
        except NoImage:
            return False

    def state(self, sid) -> dict:
        with self.lock:
            return self._read_state(sid)

    def original(self, sid) -> np.ndarray:
        with self.lock:
            self._read_state(sid)
            return self._load_png(self._dir(sid) / "h_0.png")

    def current(self, sid) -> np.ndarray:
        with self.lock:
            st = self._read_state(sid)
            return self._load_png(self._dir(sid) / st["history"][st["pos"]]["file"])

    def reference(self, sid):
        with self.lock:
            st = self._read_state(sid)
            if not st.get("has_reference"):
                return None
            return self._load_png(self._dir(sid) / "reference.png")

    # ---------- history ----------
    def push(self, sid, arr: np.ndarray, label: str):
        """Add a processed result after the current position (drops any redo steps)."""
        with self.lock:
            st = self._read_state(sid)
            d = self._dir(sid)
            for item in st["history"][st["pos"] + 1:]:            # discard redo branch
                (d / item["file"]).unlink(missing_ok=True)
            st["history"] = st["history"][: st["pos"] + 1]
            name = f"h_{st['counter']}.png"
            st["counter"] += 1
            self._save_png(arr, d / name)
            st["history"].append({"file": name, "label": label})
            while len(st["history"]) > Config.HISTORY_LIMIT + 1:  # keep index 0 (original) forever
                old = st["history"].pop(1)
                (d / old["file"]).unlink(missing_ok=True)
            st["pos"] = len(st["history"]) - 1
            st["version"] += 1
            self._write_state(sid, st)

    def undo(self, sid) -> bool:
        with self.lock:
            st = self._read_state(sid)
            if st["pos"] == 0:
                return False
            st["pos"] -= 1
            st["version"] += 1
            self._write_state(sid, st)
            return True

    def redo(self, sid) -> bool:
        with self.lock:
            st = self._read_state(sid)
            if st["pos"] >= len(st["history"]) - 1:
                return False
            st["pos"] += 1
            st["version"] += 1
            self._write_state(sid, st)
            return True

    def reset(self, sid):
        """Jump back to the original. Later steps stay available through Redo."""
        with self.lock:
            st = self._read_state(sid)
            if st["pos"] != 0:
                st["pos"] = 0
                st["version"] += 1
                self._write_state(sid, st)

    def jump(self, sid, index: int):
        with self.lock:
            st = self._read_state(sid)
            if not 0 <= index < len(st["history"]):
                raise IndexError("History step out of range")
            st["pos"] = index
            st["version"] += 1
            self._write_state(sid, st)

    # ---------- reference image ----------
    def set_reference(self, sid, arr: np.ndarray):
        with self.lock:
            st = self._read_state(sid)
            self._save_png(arr, self._dir(sid) / "reference.png")
            st["has_reference"] = True
            st["version"] += 1
            self._write_state(sid, st)
