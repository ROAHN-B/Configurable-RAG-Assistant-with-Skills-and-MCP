# API, MCP server and ingest CLI. One image, started with different commands (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    UV_HTTP_TIMEOUT=120 \
    UV_HTTP_RETRIES=8 \
    UV_LINK_MODE=copy \
    HF_HOME=/home/app/.cache/huggingface

# Docling uses the headless OpenCV build, which needs no graphics libraries (no libgl1: it pulls in Mesa and LLVM).
RUN useradd --create-home --uid 1000 app

WORKDIR /app

# uv installs Python packages much faster than pip: it downloads in parallel and resolves in milliseconds.
RUN pip install --no-cache-dir uv

# CPU-only PyTorch first: the default wheel bundles CUDA and adds several GB. Docker caches this layer.
# The uv cache is a build cache (not part of the image), so a retry after a dropped download resumes
# from the packages already fetched instead of starting over.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements.txt
RUN python -c "from transformers import PreTrainedModel; import torchvision; print('torch stack ok')"

# Fail the build now (not at the first PDF) if OpenCV cannot load. Docling's OCR package may also download
# models into its own folder the first time it runs, so let the app user write there.
RUN python -c "import cv2" \
    && (chown -R app:app "$(python -c 'import os, rapidocr; print(os.path.dirname(rapidocr.__file__))')" || true)

# Download the models (about 4 GB) BEFORE the app's code is copied in: Docker caches each layer, so editing
# the code later does not download them again. They land in HF_HOME and in the OCR package, both inside the
# image; docker-compose.yml puts HF_HOME in a volume, which starts as a copy of what is here. Build with
# --build-arg PREFETCH_MODELS=0 to skip this (the models then download on first use). A failed download
# does not fail the build. The chown is in the same RUN so the 4 GB are not stored twice.
ARG PREFETCH_MODELS=1
ARG EMBEDDING_MODEL=BAAI/bge-m3
ARG RERANKER_MODEL=BAAI/bge-reranker-base
ARG RETRIEVAL_MODE=rerank
COPY scripts/prefetch_models.py ./scripts/prefetch_models.py
COPY --chown=app:app corpus ./corpus
RUN mkdir -p /home/app/.cache/huggingface \
    && if [ "$PREFETCH_MODELS" = "1" ]; then \
         EMBEDDING_MODEL=$EMBEDDING_MODEL RERANKER_MODEL=$RERANKER_MODEL RETRIEVAL_MODE=$RETRIEVAL_MODE \
         python scripts/prefetch_models.py || echo "Model download failed; they will download on first use."; \
       fi \
    && chown -R app:app /home/app

COPY --chown=app:app app ./app
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app eval ./eval
COPY --chown=app:app skills ./skills
COPY --chown=app:app db ./db
RUN mkdir -p /app/logs && chown app:app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

# One worker on purpose: upload progress is kept in memory, so all requests must reach the same process.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]