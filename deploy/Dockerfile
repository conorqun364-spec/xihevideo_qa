FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY deploy/requirements.lock ./requirements.lock
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY src ./src
RUN pip install --no-cache-dir --no-deps .
RUN useradd --create-home --uid 10001 xihe && mkdir /data && chown xihe:xihe /data
USER xihe
ENV XIHE_DATA_DIR=/data XIHE_HOST=0.0.0.0 XIHE_PORT=8765
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl --fail http://127.0.0.1:8765/api/status || exit 1
CMD ["xihevideo", "serve"]
