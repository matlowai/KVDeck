FROM python:3.12-slim

# 1-Env-Var Model Presets (all Pure Apache-2.0):
#   KVLINK_PRESET=auto             -> olmicro-2.7b-gpu on ZeroGPU/T4/L4, olmicro-810m-cpu on $0 Free CPU Space
#   KVLINK_PRESET=olmicro-2.7b-gpu -> allenai/olmicro-2.7b-base   (~5.4 GB BF16, ZeroGPU/T4/L4 NoPE+GDN)
#   KVLINK_PRESET=olmicro-810m-cpu -> allenai/olmicro-810m-base   (~1.6 GB, $0 Free CPU Space NoPE+GDN)
#   KVLINK_PRESET=olmicro-275m-cpu -> allenai/olmicro-275m-base   (~550 MB, $0 Free CPU Space ultra-fast NoPE+GDN)
#   KVLINK_PRESET=qwen35-0.8b-cpu  -> Qwen/Qwen3.5-0.8B           (~1.6 GB, $0 Free CPU Space hybrid GDN+QSA)
#   KVLINK_PRESET=qwen25-0.5b-cpu  -> Qwen/Qwen2.5-0.5B-Instruct  (~1.0 GB, $0 Free CPU Space RoPE)
# Explicit overrides (KVLINK_MODEL, KVLINK_ARCH, KVLINK_DEVICE, KVLINK_DTYPE) remain 100% supported.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    KVLINK_PRESET=auto \
    KVLINK_MODEL= \
    KVLINK_ARCH= \
    KVLINK_DEVICE= \
    KVLINK_DTYPE= \
    OMP_NUM_THREADS=4 \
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

CMD ["sh", "-c", "if [ -f /app/hf_space/launch.py ]; then exec python3 /app/hf_space/launch.py; else exec python3 /app/launch.py; fi"]
