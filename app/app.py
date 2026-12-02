"""Flask demo for the scientific entity + relation extraction pipeline.

    python -m app.app            # http://127.0.0.1:5001 (5000 is taken by AirPlay on macOS)

Models are loaded ONCE at startup. If they are missing the page shows a
"train the models first" message and /extract returns HTTP 503 - the app never
invents predictions.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ENTITY_TYPES, MAX_INPUT_CHARS, MODELS_DIR  # noqa: E402
from src.pipeline import InputError, ModelsMissingError, Pipeline  # noqa: E402

log = logging.getLogger("sciie.app")


def create_app(models_dir: Path | str = MODELS_DIR, pipeline=None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # request body cap (bytes)
    state = {"pipeline": pipeline, "error": None}
    if pipeline is None:
        try:
            state["pipeline"] = Pipeline.load(models_dir)
            state["pipeline"].extract("Warm-up sentence for the parser .")  # load spaCy now, not on 1st request
            log.info("models loaded: %s", state["pipeline"].meta)
        except ModelsMissingError as exc:
            state["error"] = str(exc)
            log.warning(state["error"])
        except Exception as exc:  # corrupt / incompatible model files
            state["error"] = f"Could not load models ({exc.__class__.__name__}: {exc}). Re-train them."
            log.exception("model load failed")
    app.extensions["sciie_state"] = state

    def meta():
        p = state["pipeline"]
        return getattr(p, "meta", {}) if p is not None else {}

    @app.get("/")
    def index():
        return render_template("index.html", models_ready=state["pipeline"] is not None,
                               load_error=state["error"], max_chars=MAX_INPUT_CHARS,
                               entity_types=ENTITY_TYPES, meta=meta())

    @app.get("/health")
    def health():
        return jsonify(status="ok", models_loaded=state["pipeline"] is not None, models=meta())

    @app.post("/extract")
    def extract():
        if state["pipeline"] is None:
            return jsonify(error="Models are not trained yet. Train the models first: "
                                 "python -m src.benchmark", detail=state["error"]), 503
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or "text" not in payload:
            return jsonify(error='Send JSON like {"text": "..."}'), 400
        text = payload["text"]
        if isinstance(text, str) and len(text.strip()) > MAX_INPUT_CHARS:
            return jsonify(error=f"Text is too long; the limit is {MAX_INPUT_CHARS} characters"), 413
        try:
            return jsonify(state["pipeline"].extract(text))
        except InputError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            log.exception("extraction failed")
            return jsonify(error="Internal error while extracting. See the server log."), 500

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Request body too large"), 413

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    port = int(os.environ.get("PORT", "5001"))
    create_app().run(host="127.0.0.1", port=port, debug=False)
