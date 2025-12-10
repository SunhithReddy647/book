import base64
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS  # pyright: ignore[reportMissingModuleSource]

# Load env vars from .env if present (optional)
load_dotenv()

app = Flask(__name__, static_folder=None)
CORS(app)

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_INDEX = ROOT_DIR / "frontend" / "index.html"

GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"
LOCAL_TTS_MODEL: Optional[Any] = None  # lazy-loaded TTS instance when enabled
EMOTION_MODEL: Optional[Any] = None  # lazy-loaded HF pipeline
EMOTION_MODEL_PATH = ROOT_DIR / "emotion_model.sav"

MOOD_TO_QUERY = {
    "joy": "feel-good uplifting fiction",
    "sadness": "hopeful inspiring memoir",
    "anger": "conflict resolution emotional intelligence",
    "fear": "calming mindfulness self-help",
    "surprise": "twisty thrillers mystery",
    "disgust": "philosophy ethics essays",
    "neutral": "popular science technology",
}


def normalize_book(item: Dict[str, Any]) -> Dict[str, Any]:
    info = item.get("volumeInfo", {})
    sale = item.get("saleInfo", {})
    rating = info.get("averageRating", 0) or 0
    ratings_count = info.get("ratingsCount", 0) or 0
    return {
        "id": item.get("id"),
        "title": info.get("title"),
        "authors": info.get("authors", []),
        "description": info.get("description"),
        "thumbnail": info.get("imageLinks", {}).get("thumbnail"),
        "rating": rating,
        "ratingsCount": ratings_count,
        "infoLink": info.get("infoLink"),
        "buyLink": sale.get("buyLink"),
        "publishedDate": info.get("publishedDate"),
    }


def detect_mood(text: str) -> str:
    """
    Detect emotion using local serialized model at `emotion_model.sav`.
    Supports:
    - A Pipeline with predict()
    - A dict {"vectorizer": ..., "model": ...} or {"vect": ..., "clf": ...}
    Falls back to 'neutral' on failure.
    """
    global EMOTION_MODEL

    # Lazy-load local model
    if EMOTION_MODEL is None:
        try:
            import joblib  # type: ignore
        except Exception:
            return "neutral"

        if not EMOTION_MODEL_PATH.exists():
            return "neutral"

        try:
            loaded = joblib.load(EMOTION_MODEL_PATH)
            EMOTION_MODEL = loaded
        except Exception:
            return "neutral"

    try:
        model = EMOTION_MODEL
        # If it's a pipeline or estimator with predict()
        if hasattr(model, "predict"):
            pred = model.predict([text])[0]
            return str(pred).lower()
        # If it's a dict with vectorizer + classifier
        if isinstance(model, dict):
            vectorizer = model.get("vectorizer") or model.get("vect")
            clf = model.get("model") or model.get("clf")
            if vectorizer is not None and clf is not None:
                X = vectorizer.transform([text])
                pred = clf.predict(X)[0]
                return str(pred).lower()
        return "neutral"
    except Exception:
        return "neutral"


@app.route("/api/search")
def search_books():
    query = request.args.get("q", "fiction")
    max_results = int(request.args.get("limit", 12))

    params = {"q": query, "maxResults": max_results}
    # Public Google Books calls do not strictly require an API key for small volumes.
    api_key = os.getenv("GOOGLE_BOOKS_API_KEY")
    if api_key:
        params["key"] = api_key

    resp = requests.get(GOOGLE_BOOKS_URL, params=params, timeout=10)
    if resp.status_code != 200:
        return jsonify({"error": "Google Books request failed", "status": resp.status_code}), 502

    data = resp.json()
    items: List[Dict[str, Any]] = data.get("items", [])
    # Only keep books that contain a description; others are filtered out.
    books = [normalize_book(item) for item in items if item.get("volumeInfo", {}).get("description")]

    # Rank by rating (desc), then ratingsCount (desc), then title
    books_sorted = sorted(
        books,
        key=lambda b: (b.get("rating", 0), b.get("ratingsCount", 0), b.get("title") or ""),
        reverse=True,
    )

    return jsonify({"query": query, "results": books_sorted})


@app.route("/api/recommend", methods=["POST"])
def recommend_by_mood():
    """
    Recommend books based on detected mood in the provided text.
    Body: {"text": "...", "limit": 12}
    """
    body = request.get_json(force=True, silent=True) or {}
    text = body.get("text") or ""
    max_results = int(body.get("limit") or 12)

    if not text.strip():
        return jsonify({"error": "text is required"}), 400

    mood = detect_mood(text)
    query = MOOD_TO_QUERY.get(mood, "fiction")

    params = {"q": query, "maxResults": max_results}
    api_key = os.getenv("GOOGLE_BOOKS_API_KEY")
    if api_key:
        params["key"] = api_key

    resp = requests.get(GOOGLE_BOOKS_URL, params=params, timeout=10)
    if resp.status_code != 200:
        return jsonify({"error": "Google Books request failed", "status": resp.status_code}), 502

    data = resp.json()
    items: List[Dict[str, Any]] = data.get("items", [])
    books = [normalize_book(item) for item in items if item.get("volumeInfo", {}).get("description")]

    books_sorted = sorted(
        books,
        key=lambda b: (b.get("rating", 0), b.get("ratingsCount", 0), b.get("title") or ""),
        reverse=True,
    )

    return jsonify({"mood": mood, "query": query, "results": books_sorted})


@app.route("/api/tts", methods=["POST"])
def coqui_tts():
    """
    Coqui TTS endpoint.
    - Remote mode (default): uses COQUI_TTS_API_TOKEN against api.coqui.ai.
    - Local mode: set USE_LOCAL_TTS=true (and install `TTS`) to run on-device without an API key.
    """
    body = request.get_json(force=True, silent=True) or {}
    text = body.get("text") or ""
    voice = body.get("voice") or "vits"
    language = body.get("language") or os.getenv("LOCAL_TTS_LANGUAGE", "en")
    speaker_wav = body.get("speaker_wav") or os.getenv("LOCAL_TTS_SPEAKER_WAV")

    if not text.strip():
        return jsonify({"error": "text is required"}), 400

    prefer_local = os.getenv("USE_LOCAL_TTS", "false").lower() == "true"
    token = os.getenv("COQUI_TTS_API_TOKEN")

    if prefer_local or not token:
        audio_b64, error = run_local_tts(text=text, language=language, speaker_wav=speaker_wav)
        if error:
            if not token:
                # No remote token available; signal fallback to browser speech.
                return jsonify({"message": error, "fallback": True}), 501
            # Otherwise, continue to remote mode as a fallback.
        else:
            return jsonify({"audio_base64": audio_b64, "voice": voice, "mode": "local"})

    # Remote Coqui API mode
    base_url = os.getenv("COQUI_TTS_BASE_URL", "https://api.coqui.ai")

    try:
        tts_resp = requests.post(
            f"{base_url}/v2/speak",
            headers={"Authorization": f"Bearer {token}"},
            json={"text": text, "voice": voice},
            timeout=20,
        )
    except requests.RequestException:
        return jsonify({"error": "Coqui TTS request failed"}), 502

    if tts_resp.status_code != 200:
        return (
            jsonify(
                {
                    "error": "Coqui TTS returned non-200",
                    "status": tts_resp.status_code,
                    "body": tts_resp.text[:300],
                }
            ),
            502,
        )

    payload = tts_resp.json() if tts_resp.headers.get("Content-Type", "").startswith("application/json") else None
    if payload and "audio_base64" in payload:
        audio_b64 = payload["audio_base64"]
    else:
        audio_b64 = base64.b64encode(tts_resp.content).decode("ascii")

    return jsonify({"audio_base64": audio_b64, "voice": voice, "mode": "remote"})


def run_local_tts(text: str, language: str, speaker_wav: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Generate TTS audio locally using Coqui TTS library. Returns (b64, error_message)."""
    global LOCAL_TTS_MODEL
    model_name = os.getenv("LOCAL_TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")

    try:
        from TTS.api import TTS  # type: ignore
    except Exception:
        return None, "Local TTS not available. Install `TTS` (pip install TTS) and set USE_LOCAL_TTS=true."

    try:
        if LOCAL_TTS_MODEL is None:
            # Lazy-load model once to avoid repeated downloads.
            LOCAL_TTS_MODEL = TTS(model_name=model_name, gpu=False)
        tts_model = LOCAL_TTS_MODEL
    except Exception as exc:  # pragma: no cover - defensive guard
        return None, f"Failed to load local TTS model: {exc}"

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        # xtts_v2 supports speaker_wav/lang to adapt to a provided voice.
        tts_model.tts_to_file(text=text, speaker_wav=speaker_wav, language=language, file_path=tmp_path)
        with open(tmp_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("ascii")
        os.remove(tmp_path)
        return audio_b64, None
    except Exception as exc:
        return None, f"Local TTS synthesis failed: {exc}"


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    if FRONTEND_INDEX.exists():
        return send_file(FRONTEND_INDEX)
    return "Frontend not found. Ensure frontend/index.html exists.", 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

