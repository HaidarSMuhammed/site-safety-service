# Serving image: ONNX Runtime only, no PyTorch. The model is mounted at /models, never baked in.
FROM python:3.11.18-slim-bookworm AS build
COPY requirements-serve.txt .
RUN python -m venv /venv && /venv/bin/pip install --no-cache-dir -r requirements-serve.txt

FROM python:3.11.18-slim-bookworm
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /venv /venv
WORKDIR /app
COPY sitesafety sitesafety
COPY service service
ENV PATH=/venv/bin:$PATH MODEL_DIR=/models PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "service.app:from_env", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
