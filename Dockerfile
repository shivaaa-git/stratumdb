# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip wheel --no-cache-dir --wheel-dir /wheels .


FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="stratumdb" \
      org.opencontainers.image.description="Crash-safe embedded LSM-tree and MVCC snapshot storage engine" \
      org.opencontainers.image.source="https://github.com/shivaaa-git/stratumdb" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN groupadd --gid 10001 stratum \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/stratum --shell /usr/sbin/nologin stratum \
    && mkdir -p /data /opt/stratumdb/benchmarks \
    && chown -R stratum:stratum /data /opt/stratumdb

COPY --from=builder /wheels /wheels
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels stratumdb \
    && rm -rf /wheels

COPY --chown=stratum:stratum benchmarks/ycsb_bench.py /opt/stratumdb/benchmarks/ycsb_bench.py

USER stratum
WORKDIR /data
VOLUME ["/data"]

ENTRYPOINT ["stratumdb"]
CMD ["--help"]
