FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY benchmark ./benchmark
RUN pip install --upgrade pip && pip install .

COPY datasets ./datasets

VOLUME ["/app/results"]

ENTRYPOINT ["cdb-run"]
CMD ["--data", "datasets/sample.json"]
