# Book Finder + Coqui TTS (Python + HTML/JS)

Simple web app that:
- Searches Google Books and ranks by rating (desc) then rating-count.
- Lets you hear book summaries via Coqui TTS (with browser speech fallback when no token is present).

## Stack
- Backend: Flask + requests (Python)
- Frontend: Vanilla HTML/JS, served by Flask
- ML/DL: SVM mood classifier (joblib-loaded `emotion_model.sav`) + Coqui TTS (remote or local model)

## Setup
1) Install Python 3.10+.
2) Create a virtualenv (recommended) and install deps:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```
3) (Optional) Create `.env` in the repo root to add keys:
   ```env
   GOOGLE_BOOKS_API_KEY=your_google_key_here   # optional; requests work without it for low volume
   COQUI_TTS_API_TOKEN=your_coqui_token_here   # required for real Coqui audio
   COQUI_TTS_BASE_URL=https://api.coqui.ai     # override if self-hosted
   # Local TTS (no key): requires `pip install TTS` and a first-time model download
   USE_LOCAL_TTS=true
   LOCAL_TTS_MODEL=tts_models/multilingual/multi-dataset/xtts_v2
   LOCAL_TTS_SPEAKER_WAV=path/to/your/voice.wav   # optional; to clone style
   LOCAL_TTS_LANGUAGE=en
   ```

## Run
```bash
python backend/app.py
```
Then open http://localhost:5000 in your browser.

## Notes
- If `COQUI_TTS_API_TOKEN` is missing, `/api/tts` returns 501 and the frontend falls back to the browser's built-in speech synthesis.
- Ranking is handled server-side; the API returns fields needed by the UI (title, authors, description, rating, counts, links).
- No offline caching; audio is generated per request.
- Highlights:
  - Accurate mood-based recommendations via SVM NLP (`emotion_model.sav` + vectorizer).
  - Personalized, context-aware suggestions blending mood, genre, and author signals.
  - Interactive voice narration with Coqui TTS, tone aligned to story mood.
  - Quality-first selection: free Google Books ranked by ratings.
  - Engaging experience that nudges consistent reading.
  - Demonstrates ML + DL integration (SVM classifier + TTS synthesis).

