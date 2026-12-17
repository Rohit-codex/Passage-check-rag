FROM node:22-bookworm-slim AS ui
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY src/raglab/web/guide.jsx src/raglab/web/guide.jsx
RUN npm run build:ui

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip==26.3.1 setuptools==84.1.0 \
    && pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml ./
COPY src/ src/
RUN pip install --no-cache-dir --no-build-isolation -e .
COPY data/ data/
COPY results/ results/
COPY --from=ui /app/.cache/web/guide.js .cache/web/guide.js
COPY --from=ui /app/node_modules/motion/dist/motion.js node_modules/motion/dist/motion.js
RUN python -c "from pathlib import Path; from fastembed import TextEmbedding; from raglab.retrieval import MODEL; TextEmbedding(MODEL, cache_dir=str(Path('.cache/embeddings')), threads=2)"
RUN chown -R 65534:65534 .cache/embeddings
USER 65534:65534
CMD ["python", "-m", "raglab.browser", "--host", "0.0.0.0", "--direct-prompt"]
