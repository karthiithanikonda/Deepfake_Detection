FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1 \
    && pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY models models
COPY preprocessing preprocessing
COPY training training
COPY explainability explainability
COPY database database
COPY alembic.ini ./
COPY --from=web /web/dist frontend/dist
RUN useradd --create-home app \
    && mkdir -p models/checkpoints backend/results backend/fullstack_uploads backend/fullstack_results backend/fullstack_data \
    && chown -R app backend/results backend/fullstack_uploads backend/fullstack_results backend/fullstack_data
USER app
EXPOSE 8001
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8001"]
