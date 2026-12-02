"""JSON API used by the web interface.

POST /api/upload            upload the working image (multipart field "file")
POST /api/sample            load one of the bundled sample images {"name": "camera"}
POST /api/reference         upload the reference image (histogram matching etc.)
GET  /api/state             current workspace state (size, history, undo/redo flags)
GET  /api/info              Module 1 dashboard for the current image
GET  /api/image/<which>     original | current | reference  (PNG)
GET  /api/download          ?format=png|jpg|bmp|tiff|webp&which=current|original
POST /api/process           {"op": id, "params": {...}, "commit": bool}
POST /api/undo | /redo | /reset | /jump | /clear
GET  /api/catalog           categories + operations (the UI builds its forms from this)
"""
import logging
from pathlib import Path

from flask import Blueprint, Response, current_app, jsonify, make_response, request

from ..algorithms.image_info import describe_image
from ..config import Config
from ..registry import CATEGORIES, OPERATIONS, ParamError
from ..services.image_io import ImageError, decode_upload, encode_image
from ..services.processing import Context, result_to_json, run_operation
from ..services.session_store import NoImage
from ..utils.imaging import array_to_png_bytes

api = Blueprint("api", __name__, url_prefix="/api")
log = logging.getLogger("dipstudio")
COOKIE = "dip_sid"


def store():
    return current_app.config["STORE"]


def sid():
    return request.cookies.get(COOKIE)


def error(message, status=400):
    return jsonify({"ok": False, "error": message}), status


def public_state(session_id) -> dict:
    st = store().state(session_id)
    cur = store().current(session_id)
    meta = st["meta"]
    return {
        "has_image": True,
        "filename": meta.get("filename"),
        "width": int(cur.shape[1]), "height": int(cur.shape[0]),
        "channels": 1 if cur.ndim == 2 else 3,
        "pos": st["pos"],
        "history": [h["label"] for h in st["history"]],
        "can_undo": st["pos"] > 0,
        "can_redo": st["pos"] < len(st["history"]) - 1,
        "version": st["version"],
        "has_reference": st.get("has_reference", False),
        "notes": meta.get("notes", []),
    }


def _png_response(arr, filename=None):
    resp = Response(array_to_png_bytes(arr, 1), mimetype="image/png")
    # the front-end adds a unique ?v=<upload>-<version> key, so caching is safe when it is present
    resp.headers["Cache-Control"] = "private, max-age=600" if request.args.get("v") else "no-store"
    return resp


# --------------------------------------------------------------------- upload
def _start_session(data: bytes, filename: str):
    arr, meta = decode_upload(data, filename)
    new_sid = store().create(arr, meta, sid())
    resp = make_response(jsonify({"ok": True, "state": public_state(new_sid)}))
    resp.set_cookie(COOKIE, new_sid, httponly=True, samesite="Lax", max_age=Config.SESSION_TTL_HOURS * 3600)
    return resp


@api.post("/upload")
def upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return error("No file was uploaded. Choose an image first.")
    try:
        return _start_session(f.read(Config.MAX_UPLOAD_BYTES + 1), f.filename)
    except ImageError as e:
        return error(str(e))


@api.post("/sample")
def sample():
    name = (request.get_json(silent=True) or {}).get("name", "")
    folder = Config.FRONTEND_DIR / "static" / "samples"
    path = folder / f"{name}.png"
    if not name.isalnum() or not path.is_file():
        return error("Unknown sample image.", 404)
    return _start_session(path.read_bytes(), f"{name}.png")


@api.post("/reference")
def upload_reference():
    if not store().exists(sid()):
        return error("Upload the main image first.", 409)
    f = request.files.get("file")
    if f is None or not f.filename:
        return error("No reference file was uploaded.")
    try:
        arr, _ = decode_upload(f.read(Config.MAX_UPLOAD_BYTES + 1), f.filename)
    except ImageError as e:
        return error(str(e))
    store().set_reference(sid(), arr)
    return jsonify({"ok": True, "state": public_state(sid())})


# --------------------------------------------------------------------- reading
@api.get("/state")
def state():
    if not store().exists(sid()):
        return jsonify({"has_image": False})
    return jsonify(public_state(sid()))


@api.get("/info")
def info():
    try:
        st = store().state(sid())
        cur = store().current(sid())
    except NoImage:
        return error("Upload an image first.", 409)
    return jsonify({"ok": True, "info": describe_image(cur, st["meta"], is_original=(st["pos"] == 0))})


@api.get("/image/<which>")
def image(which):
    try:
        if which == "original":
            return _png_response(store().original(sid()))
        if which == "current":
            return _png_response(store().current(sid()))
        if which == "reference":
            ref = store().reference(sid())
            if ref is None:
                return error("No reference image uploaded.", 404)
            return _png_response(ref)
    except NoImage:
        return error("Upload an image first.", 409)
    return error("Unknown image.", 404)


@api.get("/download")
def download():
    try:
        which = request.args.get("which", "current")
        arr = store().original(sid()) if which == "original" else store().current(sid())
        st = store().state(sid())
    except NoImage:
        return error("Upload an image first.", 409)
    data, mime, ext = encode_image(arr, request.args.get("format", "png"))
    stem = Path(st["meta"].get("filename", "image")).stem[:60] or "image"
    suffix = "original" if which == "original" else "processed"
    resp = Response(data, mimetype=mime)
    resp.headers["Content-Disposition"] = f'attachment; filename="{stem}_{suffix}.{ext}"'
    return resp


@api.get("/catalog")
def catalog():
    cats = []
    for c in CATEGORIES:
        ops = [o.public() for o in OPERATIONS.values() if o.category == c["id"]]
        cats.append({**c, "operations": ops, "active": len(ops) > 0})
    return jsonify({"categories": cats, "operation_count": len(OPERATIONS)})


# --------------------------------------------------------------------- processing
@api.post("/process")
def process():
    body = request.get_json(silent=True) or {}
    op_id, commit = body.get("op"), bool(body.get("commit"))
    try:
        cur = store().current(sid())
    except NoImage:
        return error("Upload an image first.", 409)

    ctx = Context(lambda: store().reference(sid()))
    try:
        spec, result, params = run_operation(op_id, body.get("params") or {}, cur, ctx)
    except (ParamError, ImageError) as e:
        return error(str(e))
    except MemoryError:
        return error("The image is too large for this operation. Try a smaller image.", 413)
    except Exception as e:                                       # never leak a stack trace to the browser
        log.exception("Operation %s failed", op_id)
        return error(f"'{op_id}' failed: {e}", 500)

    payload = result_to_json(spec, result)
    payload["ok"] = True
    payload["committed"] = False
    if commit:
        if result.image is None:
            return error("This operation only produces a report; there is nothing to apply.")
        store().push(sid(), result.image, result.label or spec.title)
        payload["committed"] = True
        payload["result_image"] = None
        payload["state"] = public_state(sid())
    return jsonify(payload)


# --------------------------------------------------------------------- history
def _history_action(fn):
    try:
        fn()
        return jsonify({"ok": True, "state": public_state(sid())})
    except NoImage:
        return error("Upload an image first.", 409)


@api.post("/undo")
def undo():
    return _history_action(lambda: store().undo(sid()))


@api.post("/redo")
def redo():
    return _history_action(lambda: store().redo(sid()))


@api.post("/reset")
def reset():
    return _history_action(lambda: store().reset(sid()))


@api.post("/jump")
def jump():
    idx = (request.get_json(silent=True) or {}).get("index")
    if not isinstance(idx, int):
        return error("index must be an integer")
    try:
        store().jump(sid(), idx)
        return jsonify({"ok": True, "state": public_state(sid())})
    except IndexError:
        return error("History step out of range")
    except NoImage:
        return error("Upload an image first.", 409)


@api.post("/clear")
def clear():
    store().destroy(sid())
    resp = jsonify({"ok": True})
    resp.delete_cookie(COOKIE)
    return resp
