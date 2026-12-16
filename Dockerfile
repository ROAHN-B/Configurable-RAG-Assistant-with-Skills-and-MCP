# API, MCP server and ingest CLI. One image, started with different commands (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

# Libraries that Docling's PDF pipeline (OpenCV) needs at run time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app

# CPU-only PyTorch first: the default wheel bundles CUDA and adds several GB. Docker caches this layer.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app app ./app
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app eval ./eval
COPY --chown=app:app skills ./skills
COPY --chown=app:app corpus ./corpus
COPY --chown=app:app db ./db

# Models are downloaded on first use into this folder; docker-compose.yml keeps it in a volume.
ARG PREFETCH_MODELS=1
ARG EMBEDDING_MODEL=BAAI/bge-m3
ARG RERANKER_MODEL=BAAI/bge-reranker-base
ARG RETRIEVAL_MODE=rerank
RUN mkdir -p /home/app/.cache/huggingface /app/logs \
    && if [ "$PREFETCH_MODELS" = "1" ]; then \
         EMBEDDING_MODEL=$EMBEDDING_MODEL RERANKER_MODEL=$RERANKER_MODEL RETRIEVAL_MODE=$RETRIEVAL_MODE \
         python -m scripts.prefetch_models || echo "Model download failed; they will download on first use."; \
       fi \
    && chown -R app:app /home/app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

# One worker on purpose: upload progress is kept in memory, so all requests must reach the same process.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]