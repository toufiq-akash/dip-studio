"""End-to-end tests through the HTTP API: upload -> sequential operations -> undo/redo -> download."""
import io

import numpy as np
from PIL import Image

from .conftest import png_bytes


def load_png(resp):
    return np.array(Image.open(io.BytesIO(resp.data)))


def test_upload_and_state(client, upload, color_image):
    r = upload(png_bytes(color_image))
    assert r.status_code == 200 and r.json["state"]["width"] == 80 and r.json["state"]["channels"] == 3
    assert client.get("/api/state").json["history"] == ["Original"]


def test_no_session_state(client):
    assert client.get("/api/state").json == {"has_image": False}
    assert client.post("/api/process", json={"op": "negative"}).status_code == 409


def test_sequential_ops_undo_redo_reset(client, upload, color_image):
    upload(png_bytes(color_image))
    r = client.post("/api/process", json={"op": "grayscale", "params": {}, "commit": True})
    assert r.json["committed"] and r.json["state"]["channels"] == 1
    r = client.post("/api/process", json={"op": "negative", "commit": True})
    assert r.json["state"]["pos"] == 2
    cur = load_png(client.get("/api/image/current"))
    gray = load_png(client.get("/api/image/original"))
    assert cur.ndim == 2 and np.array_equal(gray, color_image)           # original untouched

    assert client.post("/api/undo").json["state"]["pos"] == 1
    assert client.post("/api/redo").json["state"]["pos"] == 2
    st = client.post("/api/reset").json["state"]
    assert st["pos"] == 0 and st["channels"] == 3 and st["can_redo"]
    # new op after reset drops the redo branch
    st = client.post("/api/process", json={"op": "negative", "commit": True}).json["state"]
    assert st["history"] == ["Original", "Negative"] and not st["can_redo"]


def test_preview_does_not_change_history(client, upload, color_image):
    upload(png_bytes(color_image))
    r = client.post("/api/process", json={"op": "negative", "commit": False})
    assert r.json["result_image"].startswith("data:image/png;base64,") and not r.json["committed"]
    assert client.get("/api/state").json["pos"] == 0


def test_analysis_cannot_be_applied(client, upload, color_image):
    upload(png_bytes(color_image))
    assert client.post("/api/process", json={"op": "rgb_channels", "commit": True}).status_code == 400
    assert len(client.post("/api/process", json={"op": "rgb_channels"}).json["panels"]) == 6


def test_download_integrity(client, upload, color_image):
    upload(png_bytes(color_image))
    client.post("/api/process", json={"op": "negative", "commit": True})
    d = client.get("/api/download?format=png")
    assert "attachment" in d.headers["Content-Disposition"] and d.mimetype == "image/png"
    assert np.array_equal(load_png(d), 255 - color_image)                  # lossless round trip
    assert client.get("/api/download?format=jpg").mimetype == "image/jpeg"
    assert np.array_equal(load_png(client.get("/api/download?which=original")), color_image)


def test_invalid_uploads(client, upload):
    assert upload(b"not an image at all").status_code == 400
    assert upload(b"").status_code == 400
    assert upload(b"#!/usr/bin/env python\nprint('hi')", "evil.py").status_code == 400
    r = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and "No file" in r.json["error"]
    assert upload(b"\x89PNG\r\n\x1a\ntruncated").status_code == 400      # PNG signature but no data


def test_unsupported_format_rejected(client, upload):
    buf = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(buf, format="PPM")
    r = upload(buf.getvalue(), "x.ppm")
    assert r.status_code == 400 and "Unsupported" in r.json["error"]


def test_too_large_upload(client, upload, monkeypatch):
    from backend.config import Config
    monkeypatch.setattr(Config, "MAX_UPLOAD_BYTES", 1000)
    big = png_bytes(np.random.default_rng(0).integers(0, 256, (100, 100, 3), dtype=np.uint8))
    assert upload(big).status_code in (400, 413)


def test_large_image_is_downscaled(client, upload, monkeypatch):
    from backend.config import Config
    monkeypatch.setattr(Config, "MAX_WORKING_DIM", 100)
    r = upload(png_bytes(np.zeros((200, 400, 3), np.uint8)))
    assert (r.json["state"]["width"], r.json["state"]["height"]) == (100, 50)
    assert any("down-scaled" in n for n in r.json["state"]["notes"])


def test_image_modes(client, upload):
    rng = np.random.default_rng(2)
    gray = rng.integers(0, 256, (20, 30), dtype=np.uint8)
    assert upload(png_bytes(gray)).json["state"]["channels"] == 1
    assert client.get("/api/info").json["info"]["type"] == "Grayscale"

    pal = Image.fromarray(rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)).quantize(8)
    buf = io.BytesIO(); pal.save(buf, format="PNG")
    upload(buf.getvalue())
    assert client.get("/api/info").json["info"]["type"] == "Indexed"
    client.post("/api/process", json={"op": "negative", "commit": True})
    assert client.get("/api/info").json["info"]["type"] == "RGB / True Color"      # no longer the raw indexed file

    binary = Image.fromarray((rng.integers(0, 2, (20, 30)) * 255).astype(np.uint8)).convert("1")
    buf = io.BytesIO(); binary.save(buf, format="PNG")
    upload(buf.getvalue())
    assert client.get("/api/info").json["info"]["type"] == "Binary"

    rgba = np.dstack([rng.integers(0, 256, (10, 10, 3), dtype=np.uint8), np.full((10, 10), 128, np.uint8)])
    r = upload(png_bytes(rgba, "RGBA"))
    assert r.json["state"]["channels"] == 3 and any("Transparency" in n for n in r.json["state"]["notes"])


def test_bad_params_return_400(client, upload, color_image):
    upload(png_bytes(color_image))
    r = client.post("/api/process", json={"op": "binary", "params": {"threshold": 9999, "method": "manual"}})
    assert r.status_code == 400 and "between" in r.json["error"]
    assert client.post("/api/process", json={"op": "nope"}).status_code == 400


def test_history_limit_keeps_original(client, upload, color_image, monkeypatch):
    from backend.config import Config
    monkeypatch.setattr(Config, "HISTORY_LIMIT", 3)
    upload(png_bytes(color_image))
    for _ in range(6):
        client.post("/api/process", json={"op": "negative", "commit": True})
    st = client.get("/api/state").json
    assert len(st["history"]) == 4 and st["history"][0] == "Original"
    assert np.array_equal(load_png(client.get("/api/image/original")), color_image)


def test_catalog_and_sessions_isolated(app, color_image):
    c1, c2 = app.test_client(), app.test_client()
    c1.post("/api/upload", data={"file": (io.BytesIO(png_bytes(color_image)), "a.png")}, content_type="multipart/form-data")
    assert c2.get("/api/state").json == {"has_image": False}
    cat = c1.get("/api/catalog").json
    assert cat["operation_count"] >= 10 and any(c["id"] == "intensity" and c["active"] for c in cat["categories"])


def test_sample_images_work(client):
    for name in ("astronaut", "camera", "coins", "moon"):
        assert client.post("/api/sample", json={"name": name}).status_code == 200
    assert client.post("/api/sample", json={"name": "../../etc/passwd"}).status_code == 404


def test_jump_clear_and_reference_endpoints(client, upload, color_image):
    upload(png_bytes(color_image))
    for op in ("negative", "grayscale", "negative"):
        client.post("/api/process", json={"op": op, "commit": True})
    assert client.post("/api/jump", json={"index": 1}).json["state"]["pos"] == 1
    assert np.array_equal(load_png(client.get("/api/image/current")), 255 - color_image)
    assert client.post("/api/jump", json={"index": 99}).status_code == 400
    assert client.post("/api/jump", json={"index": "x"}).status_code == 400
    # reference image: needs a main image, is stored, used by an operation, replaced by a new upload
    ref = np.random.default_rng(5).integers(0, 256, (30, 30), dtype=np.uint8)
    assert client.get("/api/image/reference").status_code == 404
    r = client.post("/api/reference", data={"file": (io.BytesIO(png_bytes(ref)), "ref.png")}, content_type="multipart/form-data")
    assert r.status_code == 200 and r.json["state"]["has_reference"]
    assert np.array_equal(load_png(client.get("/api/image/reference")), ref)
    out = client.post("/api/process", json={"op": "hist_match", "params": {}, "commit": True})
    assert out.status_code == 200 and out.json["committed"]
    assert client.post("/api/reference", data={"file": (io.BytesIO(b"junk"), "r.png")}, content_type="multipart/form-data").status_code == 400
    # clear removes the session
    assert client.post("/api/clear").status_code == 200
    assert client.get("/api/state").json == {"has_image": False}
    assert client.get("/api/image/current").status_code == 409


def test_reference_required_message_and_no_session_reference(client, upload, color_image):
    assert client.post("/api/reference", data={"file": (io.BytesIO(png_bytes(color_image)), "r.png")}, content_type="multipart/form-data").status_code == 409
    upload(png_bytes(color_image))
    r = client.post("/api/process", json={"op": "hist_match", "params": {}})
    assert r.status_code == 400 and "reference" in r.json["error"].lower()


def test_new_operations_chain_through_api(client):
    """A realistic multi-module session on a real sample, ending in a download that matches the stored result."""
    assert client.post("/api/sample", json={"name": "coins"}).status_code == 200
    steps = [("gaussian_filter", {"size": 5}), ("resize", {"mode": "factor", "fx": 0.5, "fy": 0.5, "method": "bicubic"}),
             ("hist_equalize", {}), ("affine_transform", {"angle": 15, "canvas": "expand"}), ("quantize_uniform", {"mode": "3"})]
    for op, params in steps:
        r = client.post("/api/process", json={"op": op, "params": params, "commit": True})
        assert r.status_code == 200 and r.json["committed"], (op, r.json)
    st = client.get("/api/state").json
    assert st["pos"] == 5 and st["width"] > 192 and st["history"][1] == "Gaussian 5x5"
    cur = load_png(client.get("/api/image/current"))
    assert len(np.unique(cur)) <= 9 and np.array_equal(load_png(client.get("/api/download?format=png")), cur)
    assert client.get("/api/info").json["info"]["width"] == cur.shape[1]
    for _ in range(5):
        client.post("/api/undo")
    assert client.get("/api/state").json["width"] == 384                              # back to the original coins image


def test_fingerprint_sample_is_available(client):
    r = client.post("/api/sample", json={"name": "fingerprint"})
    assert r.status_code == 200 and r.json["state"]["width"] == 320
    assert client.post("/api/process", json={"op": "fingerprint_pipeline", "params": {}}).json["metrics"]["Total minutiae"] > 5
