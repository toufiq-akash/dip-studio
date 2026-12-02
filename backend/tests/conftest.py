import io

import numpy as np
import pytest
from PIL import Image

from backend.app import create_app


@pytest.fixture()
def app(tmp_path):
    return create_app(session_dir=tmp_path / "sessions")


@pytest.fixture()
def client(app):
    return app.test_client()


def png_bytes(arr, mode=None, fmt="PNG"):
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def color_image():
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)


@pytest.fixture()
def upload(client):
    def _upload(data, name="test.png"):
        return client.post("/api/upload", data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")
    return _upload
