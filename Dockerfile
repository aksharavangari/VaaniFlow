# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    VAANIFLOW_MAX_CONCURRENT=2 \
    VAANIFLOW_RATE_LIMIT_REQUESTS=60 \
    VAANIFLOW_RATE_LIMIT_WINDOW_SECONDS=60 \
    VAANIFLOW_MAX_BODY_BYTES=16384 \
    PORT=7860

# System dependency required by English G2P (espeak-ng).
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (Render/container compatible).
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip && python -m pip install -r /app/requirements.txt

# Optional: prefetch official model files during build for reliable startup.
# Enable with: --build-arg PREFETCH_MODELS=1
# Downloads only required model files from official Viswam AI repos.
ARG PREFETCH_MODELS=0
ARG TELUGU_MODEL_REVISION=58cda47c151bade855a8d9ddf83fd4eb0d293ab3
ARG HINDI_MODEL_REVISION=055a2e63fd16783a5316e57cf175e4cc143436e3
ARG ENGLISH_MODEL_REVISION=0c7212726e818224f5f76e53cb68bf20de774c7f
RUN if [ "$PREFETCH_MODELS" = "1" ]; then python -c "from huggingface_hub import snapshot_download; \
models=[('viswamaicoe/vachik-spanda-telugu-callcentre-5M','${TELUGU_MODEL_REVISION}'),('viswamaicoe/vachik-spanda-hindi-5M','${HINDI_MODEL_REVISION}'),('viswamaicoe/vachik-spanda-english-5M','${ENGLISH_MODEL_REVISION}')]; \
files=['encoder.onnx','decoder.onnx','conditioning.onnx','vocoder_step.onnx','config.json','tokenizer.json']; \
[print('prefetched', repo, rev, snapshot_download(repo_id=repo, revision=rev, allow_patterns=files)) for repo,rev in models]"; fi

COPY --chown=user:user app /app/app
COPY --chown=user:user run.py /app/run.py
COPY --chown=user:user README.md /app/README.md

USER user
EXPOSE 7860

CMD ["sh", "-c", "python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
