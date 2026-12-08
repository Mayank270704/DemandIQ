# DemandIQ forecast API (FastAPI + LightGBM).
#
# Build:  docker build -t demandiq-api .
# Run:    docker run -p 8000:8000 -v "$(pwd)/data/raw:/app/data/raw:ro" demandiq-api
#
# data/raw/train.csv is not baked into the image (see .dockerignore): mount it at run time.
# models/*.txt are gitignored, so they are only in the image if they were trained locally
# before building; otherwise mount models/ the same way.

FROM python:3.13-slim

# No .pyc files in the image; log output straight to the console.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM's wheel links against the OpenMP runtime, which slim images do not ship.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so code changes do not invalidate this (slow) layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as an unprivileged user. data/raw is created so the mount point exists either way.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/raw \
    && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 8000

# /health does not load the data or the model, so it is cheap. curl is not in slim images.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
