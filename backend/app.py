"""Flask application factory."""
import logging

from flask import Flask, jsonify, send_from_directory
from werkzeug.exceptions import HTTPException

from .config import Config
from .routes.api import api
from .services.session_store import SessionStore


def create_app(session_dir=None) -> Flask:
    from . import algorithms  # noqa: F401  - registers all operations

    app = Flask(__name__, static_folder=str(Config.FRONTEND_DIR / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_UPLOAD_BYTES + 1024 * 1024
    app.config["STORE"] = SessionStore(session_dir or Config.SESSION_DIR)
    app.register_blueprint(api)
    logging.basicConfig(level=logging.INFO)

    @app.get("/")
    def index():
        resp = send_from_directory(Config.FRONTEND_DIR, "index.html")
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.errorhandler(HTTPException)
    def http_error(e):
        msg = "The file is too large." if e.code == 413 else e.description
        return jsonify({"ok": False, "error": msg}), e.code

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return resp

    return app
