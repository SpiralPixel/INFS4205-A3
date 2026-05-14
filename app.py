from __future__ import annotations

import base64
import binascii
import json
import sys
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory, stream_with_context
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from macro_coach.config import DATA_DIR, load_environment
from macro_coach.graph import run_agent
from macro_coach.retrieval import RetrievalIndex
from macro_coach.schemas import CoachState, UserMemory

load_environment()

app = Flask(__name__)
index = RetrievalIndex()
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/screenshots/<path:filename>")
def screenshot(filename: str):
    return send_from_directory(DATA_DIR / "screenshots", filename)


@app.route("/api/status")
def status():
    try:
        from macro_coach.llm import GEMINI_MODEL, GEMINI_API_KEY

        return jsonify(
            {
                "ok": bool(GEMINI_API_KEY),
                "model": GEMINI_MODEL,
                "case_count": len(index.cases),
                "image_index": index.image_index_status(),
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "model": None, "case_count": len(index.cases), "error": str(exc)})


@app.route("/api/cases")
def cases():
    payload = []
    for case in index.cases:
        payload.append(
            {
                "id": case.id,
                "caption": case.caption,
                "tags": case.tags,
                "recommended_action": case.recommended_action,
                "rationale": case.rationale,
                "image_url": f"/screenshots/{Path(case.image_path).name}",
            }
        )
    return jsonify({"cases": payload})


@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.get_json(force=True)
    prompt = str(data.get("prompt", "")).strip()
    case_id = data.get("case_id") or None
    image_payload = data.get("image") or None
    variant = data.get("variant") or "final"
    memory_payload = data.get("memory") or {}

    if not prompt:
        return jsonify({"error": "Prompt is required."}), 400

    if case_id and not index.get_case(case_id):
        return jsonify({"error": f"Unknown case id: {case_id}"}), 400

    try:
        memory = UserMemory.model_validate(memory_payload)
    except Exception as exc:
        return jsonify({"error": f"Invalid memory payload: {exc}"}), 400

    try:
        image_path = _save_image_payload(image_payload) if image_payload else None
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    def stream():
        try:
            state = CoachState(
                question=prompt,
                case_id=case_id,
                image_path=str(image_path) if image_path else None,
                variant=variant,
                memory=memory,
            )
            result = run_agent(state, index)
            print("\n[DEBUG] CoachState")
            print(result.model_dump_json(indent=2))
            answer = result.final_answer or "No response generated."
            for token in _chunk_text(answer):
                yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"
            yield f"data: {json.dumps({'token': '', 'done': True})}\n\n"
        except Exception as exc:
            message = f"Error: {exc}"
            yield f"data: {json.dumps({'token': message, 'done': True})}\n\n"

    return Response(stream_with_context(stream()), mimetype="text/event-stream")


def _chunk_text(text: str, size: int = 18):
    for start in range(0, len(text), size):
        yield text[start : start + size]


def _save_image_payload(image_payload: str) -> Path:
    payload = image_payload.strip()
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]

    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Uploaded image is not valid base64.") from exc

    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Uploaded image is too large. Please use an image under 8 MB.")

    image_path = UPLOAD_DIR / f"{uuid.uuid4().hex}.png"
    try:
        from io import BytesIO

        image = Image.open(BytesIO(raw))
        image.verify()
        image = Image.open(BytesIO(raw))
        image.thumbnail((1600, 1600))
        image.save(image_path, format="PNG")
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a recognised image.") from exc

    return image_path


if __name__ == "__main__":
    print("\n  League Macro Coach -> http://localhost:5001\n")
    app.run(host="0.0.0.0", port=5001, debug=True)
