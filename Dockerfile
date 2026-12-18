FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Chroma build support plus PDF/OCR runtime dependencies used by services/parser.py.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-chi-sim \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-excludes.txt ./
RUN pip install --no-cache-dir --retries 5 --timeout 120 uv==0.13.10 \
    && uv pip install --system --no-cache --excludes requirements-excludes.txt -r requirements.txt

# Optional web-search runtime is isolated: its MCP server version must not
# upgrade the application's MCP client, Starlette, or FastAPI dependencies.
ARG INSTALL_KNOWLEDGE_WEB=false
RUN if [ "$INSTALL_KNOWLEDGE_WEB" = "true" ]; then \
      python -m venv /opt/studyloop-ddg \
      && /opt/studyloop-ddg/bin/pip install --no-cache-dir 'duckduckgo-mcp-server==0.7.0'; \
    fi

RUN groupadd --gid 10001 studyloop \
    && useradd --uid 10001 --gid studyloop --no-create-home \
        --home-dir /app --shell /usr/sbin/nologin studyloop

COPY --chown=studyloop:studyloop . .

# Chroma and local checkpoint/SQLite fallbacks must remain writable when the
# image is run without PostgreSQL as well as when Compose mounts a fresh volume.
RUN mkdir -p /app/chroma_db /app/.checkpoints \
    && chown -R studyloop:studyloop /app

USER studyloop

RUN python scripts/verify_json_runtime.py

EXPOSE 8001

HEALTHCHECK --interval=10s --timeout=6s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health/ready', timeout=5).read()" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1", "--no-access-log"]
