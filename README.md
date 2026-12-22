# VaaniFlow

**Give Every Text a Voice.**

VaaniFlow is a multilingual AI Text-to-Speech web application powered by official Viswam AI Vachik Spanda ONNX models. It supports Telugu, Hindi, and English speech generation with a FastAPI backend and a browser UI for playback and WAV download.

## Live Demo

**[https://vaaniflow-iccf.onrender.com](https://vaaniflow-iccf.onrender.com)**

> **Note:** This demo is hosted on Render free hosting. The service may take 30-60 seconds to wake up on the first visit (cold-start delay). After it wakes up, speech generation works normally.

## Features

- Multilingual TTS: **Telugu**, **Hindi**, **English**
- Real-time speech generation via local ONNX Runtime inference (CPU)
- Web UI with language selection, text editor, waveform visualization, audio playback, and WAV download
- 16 kHz mono 16-bit PCM WAV output
- Input validation and script-aware checks (including Hindi native punctuation `।` / `॥`)
- Public-API safeguards: 500-character limit, request body size limit, rate limiting, and bounded inference concurrency
- Docker-based deployment (Render Docker web service compatible)

## Official Models (Viswam AI)

VaaniFlow uses only these official Vachik Spanda models:

| Language | Model |
|---|---|
| Telugu | [`viswamaicoe/vachik-spanda-telugu-callcentre-5M`](https://huggingface.co/viswamaicoe/vachik-spanda-telugu-callcentre-5M) |
| Hindi | [`viswamaicoe/vachik-spanda-hindi-5M`](https://huggingface.co/viswamaicoe/vachik-spanda-hindi-5M) |
| English | [`viswamaicoe/vachik-spanda-english-5M`](https://huggingface.co/viswamaicoe/vachik-spanda-english-5M) |

Model weights are not included in this Git repository. They can be prefetched during Docker build (`PREFETCH_MODELS=1`) or downloaded at runtime if not already cached.

## Architecture

- **Frontend:** Static HTML/CSS/JS (`app/static/`) served by FastAPI
- **API:** FastAPI (`app/main.py`)
  - `GET /api/health`
  - `GET /api/languages`
  - `POST /api/tts` (`{ "text": "...", "language": "telugu|hindi|english" }`)
- **TTS service:** `app/tts_service.py` validates input, enforces limits/concurrency, and routes to language engines
- **ONNX engine:** `app/onnx_engine.py` runs official Vachik Spanda ONNX graphs (`encoder`, `decoder`, `conditioning`, `vocoder_step`) with ONNX Runtime
- **G2P/frontends:** `app/telugu_g2p.py`, `app/hindi_g2p.py`, `app/english_g2p.py`
- **English post-processing:** conservative English-only de-click repair (`app/english_audio.py`), no loudness normalization/compression

## Requirements

- Python 3.11+ (development tested with Python 3.13)
- `espeak-ng` system package (required for English G2P)
- Python packages from `requirements.txt`

## Local Installation

```bash
git clone <your-repo-url>
cd VaaniFlow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install `espeak-ng` (Ubuntu/Debian):

```bash
sudo apt-get update
sudo apt-get install -y espeak-ng
```

## Run Locally

```bash
source .venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open: `http://127.0.0.1:8000`

## API

### `POST /api/tts`

Request:

```json
{
  "text": "నమస్తే",
  "language": "telugu"
}
```

Response:
- `200` `audio/wav` (16 kHz mono PCM16)
- `400` invalid input / text too long
- `413` request body too large
- `429` rate limit exceeded
- `503` server busy / model unavailable
- `500` synthesis error

### Limits / Safeguards

- Max text length: **500 characters** (all languages)
- Request body size limit: `VAANIFLOW_MAX_BODY_BYTES` (default `16384`)
- Rate limit: `VAANIFLOW_RATE_LIMIT_REQUESTS` per `VAANIFLOW_RATE_LIMIT_WINDOW_SECONDS` (defaults `60` / `60`)
- Bounded inference concurrency: `VAANIFLOW_MAX_CONCURRENT` (default `2`)
- Rate-limit identity uses socket remote address by default; set `VAANIFLOW_TRUST_PROXY=1` only when running behind a trusted reverse proxy.

## Docker

Build:

```bash
docker build -t vaaniflow .
```

Run:

```bash
docker run --rm -p 7860:7860 -e PORT=7860 vaaniflow
```

Open: `http://127.0.0.1:7860`

For reliable startup (prefetch official model files at build time; downloads model weights from Hugging Face):

```bash
docker build --build-arg PREFETCH_MODELS=1 -t vaaniflow .
```

The container uses a non-root user and starts uvicorn without reload on `0.0.0.0:${PORT}`.

## Deploy to Render (Docker Web Service)

Use the Render dashboard (no `render.yaml` required):

1. Push this repository to GitHub/GitLab.
2. In Render, create a **New + > Web Service** and connect the repository.
3. Select **Docker** as the runtime/environment.
4. Set the service region/plan as needed.
5. Render provides `PORT` automatically; the container command binds to `0.0.0.0:${PORT}`.
6. Recommended: set build arg `PREFETCH_MODELS=1` so model files are baked into the image for reliable cold starts.
7. Recommended for Render free tier: set `VAANIFLOW_MAX_CONCURRENT=1` (512MB/0.1 CPU) to reduce memory/CPU pressure; keep `PREFETCH_MODELS=1`.
8. Optional environment variables: `VAANIFLOW_MAX_CONCURRENT`, `VAANIFLOW_RATE_LIMIT_REQUESTS`, `VAANIFLOW_RATE_LIMIT_WINDOW_SECONDS`, `VAANIFLOW_MAX_BODY_BYTES`, `VAANIFLOW_TRUST_PROXY=1` (when behind Render proxy).
9. Deploy and verify `/api/health` and `/api/tts` for Telugu, Hindi, and English.

## Privacy (Hosted Deployment)

When deployed as a public hosted demo, the text you submit is sent to the server for TTS inference and the generated audio is returned to your browser. Do not submit sensitive personal data. If you run VaaniFlow locally on your own machine, processing stays on that machine.

## License

- **VaaniFlow original application code** (this repository's source code, UI, and scripts authored for VaaniFlow) is licensed under the **MIT License**. See [`LICENSE`](./LICENSE).
- **AI model weights/files are NOT licensed under MIT.** VaaniFlow uses official Viswam AI Vachik Spanda models; model cards indicate **CC-BY-4.0**. Model distributions also include upstream notices (e.g., PiVo Apache-2.0 and Opus/FARGAN BSD-3-Clause). Review the official model cards and included license files before redistribution/hosting.
- **Third-party dependencies and system packages** remain under their own licenses (Python packages in `requirements.txt`, `espeak-ng`, container base image packages, etc.). See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).

This MIT license applies only to original VaaniFlow application code and does not relicense any third-party code or model weights.

## Notes

- English G2P uses `espeak-ng`.
- The app does not log user text or generated audio by default.
- Model files are cached under `HF_HOME` (Docker default: `/app/.cache/huggingface`).
