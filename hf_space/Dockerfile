FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    KVLINK_MODEL=allenai/olmicro-2.7b-base \
    KVLINK_ARCH=auto \
    KVLINK_DEVICE=auto \
    KVLINK_DTYPE=auto \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch "transformers>=5.5.0,<5.20.0" accelerate

COPY . /app

# Works cleanly both from repo root (editable/local wheel) and when hf_space/ is deployed standalone!
RUN if [ -f /app/pyproject.toml ]; then \
      pip install --no-cache-dir --no-deps /app; \
    else \
      pip install --no-cache-dir --no-deps "git+https://github.com/matlowai/KVDeck.git"; \
    fi

EXPOSE 7860

CMD ["sh", "-c", "python3 -m kvlink.studio.server --host 0.0.0.0 --port ${PORT} --workspace /app --adapter transformers --model ${KVLINK_MODEL} --arch ${KVLINK_ARCH} --device ${KVLINK_DEVICE} --dtype ${KVLINK_DTYPE} --trust-remote-code --allow-host .hf.space"]
