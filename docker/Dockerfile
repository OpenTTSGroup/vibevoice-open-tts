# syntax=docker/dockerfile:1.7

# ============================================================================
# Build arguments
#   CUDA_VERSION    — base image CUDA version. Matches the cu128 torch wheel.
#   UBUNTU_VERSION  — base OS.
#   TORCH_VERSION   — PyTorch version installed into the venv.
#   TORCH_CUDA_TAG  — PyTorch wheel index tag matching CUDA_VERSION.
#   INSTALL_FLASH_ATTN — build-time flag to install flash-attn 2.x for faster
#                        attention on CUDA. Set to "false" to skip and fall
#                        back to SDPA at runtime (lower quality per upstream).
# ============================================================================
ARG CUDA_VERSION=12.4.1
ARG UBUNTU_VERSION=22.04
ARG TORCH_VERSION=2.6.0
ARG TORCH_CUDA_TAG=cu124
ARG FLASH_ATTN_VERSION=2.7.4.post1
ARG INSTALL_FLASH_ATTN=true

# ============================================================================
# Builder: python venv with torch, VibeVoice engine, and the API layer.
# ============================================================================
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION} AS builder

ARG TORCH_VERSION
ARG TORCH_CUDA_TAG
ARG FLASH_ATTN_VERSION
ARG INSTALL_FLASH_ATTN

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-venv \
        python3.10-dev \
        python3-pip \
        build-essential \
        git \
        ca-certificates \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --upgrade pip

# PyTorch — installed first so flash-attn can link against its ABI.
RUN pip install --index-url https://download.pytorch.org/whl/${TORCH_CUDA_TAG} \
        torch==${TORCH_VERSION} torchaudio==${TORCH_VERSION}

# API layer dependencies (fastapi / pydantic / soundfile / av / pyyaml).
COPY docker/requirements.api.txt /tmp/requirements.api.txt
RUN pip install -r /tmp/requirements.api.txt

# VibeVoice runtime deps (curated subset of engine/pyproject.toml).
COPY docker/requirements.engine.txt /tmp/requirements.engine.txt
RUN pip install -r /tmp/requirements.engine.txt

# Upstream VibeVoice package. The engine ships a pyproject.toml, so we install
# it as a proper package (--no-deps because requirements.engine.txt already
# pinned the versions we want).
COPY engine /build/engine
RUN pip install --no-deps /build/engine

# flash-attn 2.x — best-effort install. The prebuilt wheel for cu12 / torch 2.6
# / python 3.10 is small and fast. If it fails for any reason we continue
# with SDPA (the engine falls back automatically).
RUN if [ "${INSTALL_FLASH_ATTN}" = "true" ]; then \
        pip install packaging ninja wheel && \
        (pip install flash-attn==${FLASH_ATTN_VERSION} --no-build-isolation \
            || echo "flash-attn install failed; runtime will fall back to sdpa"); \
    else \
        echo "flash-attn skipped via INSTALL_FLASH_ATTN=false"; \
    fi

# Strip bytecode caches left behind by the builds above.
RUN find /opt/venv -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true

# ============================================================================
# Runtime: minimal image carrying only the venv + engine tree + app/.
# ============================================================================
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/api \
    VIBEVOICE_ENGINE_ROOT=/opt/api/engine

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        ffmpeg \
        libsndfile1 \
        ca-certificates \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

WORKDIR /opt/api

# The engine submodule is pip-installed in the builder, but we also copy the
# tree so demo/voices/streaming_model/*.pt is available at runtime.
COPY engine /opt/api/engine
COPY app /opt/api/app
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

VOLUME ["/voices", "/root/.cache"]
EXPOSE 8000

ENTRYPOINT ["/entrypoint.sh"]
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
