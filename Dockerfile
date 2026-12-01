# One image = API + web page. Used by `docker compose up` and by Hugging Face Spaces.
# ── Stage 1: build the React front end ─────────────────────────────────────────
FROM node:20-slim AS frontend
WORKDIR /src
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci
COPY app/frontend/ ./
RUN npm run build

# ── Stage 2: Python API that also serves the built page ───────────────────────
FROM python:3.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1
# libgomp1: OpenMP runtime needed by CatBoost; curl: health check
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user app/backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt
COPY --chown=user app/backend/app ./app
COPY --chown=user app/backend/model ./model
COPY --chown=user --from=frontend /src/dist ./frontend_dist
USER user

ENV PD_MODEL_DIR=/home/user/app/model \
    PD_FRONTEND_DIST=/home/user/app/frontend_dist \
    LOG_LEVEL=INFO \
    PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:${PORT}/health || exit 1
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
