FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Runtime deps only (test-only packages are skipped to keep the image small)
COPY requirements.txt .
RUN grep -Eiv '^(pytest|hypothesis)' requirements.txt > requirements.runtime.txt \
    && pip install -r requirements.runtime.txt

COPY gateway ./gateway

RUN useradd --system --no-create-home app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"

# Single worker on purpose: the semantic cache, breakers and cooldowns live in process memory.
# --no-access-log: the gateway writes its own structured access log (with request_id), so uvicorn's would duplicate it.
CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
