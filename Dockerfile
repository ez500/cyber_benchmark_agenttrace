FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Chromium + its runtime libs so Kaleido (used by `cdb-plots`) can render
# Plotly figures to PNG. `BROWSER_PATH` is read by Choreographer (Kaleido's
# headless-browser driver) to locate the binary without running
# `kaleido_get_chrome`.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
         git \
         chromium \
         libnss3 libatk-bridge2.0-0 libcups2 libxcomposite1 libxdamage1 \
         libxfixes3 libxrandr2 libgbm1 libxkbcommon0 libpango-1.0-0 \
         libcairo2 libasound2 \
    && rm -rf /var/lib/apt/lists/*

ENV BROWSER_PATH=/usr/bin/chromium

COPY pyproject.toml ./
COPY benchmark ./benchmark
# Editable install: the modules read their own `reference/` and the sibling
# `datasets/` / `hunts/` via `Path(__file__).parent[.parent]`, so the package
# must stay rooted at `/app/benchmark/` rather than being copied into
# site-packages.
RUN pip install --upgrade pip && pip install -e .

COPY datasets ./datasets
COPY agenttrace/ ./agenttrace/
COPY agent_logs ./agent_logs

VOLUME ["/app/benchmark/hunts", "/app/outputs"]

CMD ["cdb-runner", "--yes"]
