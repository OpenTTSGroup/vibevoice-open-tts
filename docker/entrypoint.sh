#!/usr/bin/env bash
set -euo pipefail

# Engine defaults
: "${VIBEVOICE_VARIANT:=realtime}"
: "${VIBEVOICE_DEVICE:=auto}"
: "${VIBEVOICE_DTYPE:=bfloat16}"
: "${VIBEVOICE_ATTN_IMPL:=auto}"
: "${VIBEVOICE_INFERENCE_STEPS:=5}"
: "${VIBEVOICE_CFG_SCALE:=1.3}"
: "${VIBEVOICE_DEFAULT_VOICE:=en-Wayne_man}"
: "${VIBEVOICE_ENGINE_ROOT:=/opt/api/engine}"

# Service-level defaults
: "${VOICES_DIR:=/voices}"
: "${HOST:=0.0.0.0}"
: "${PORT:=8000}"
: "${LOG_LEVEL:=info}"
: "${CORS_ENABLED:=false}"
: "${PYTHONPATH:=/opt/api}"

export VIBEVOICE_VARIANT VIBEVOICE_DEVICE VIBEVOICE_DTYPE VIBEVOICE_ATTN_IMPL \
       VIBEVOICE_INFERENCE_STEPS VIBEVOICE_CFG_SCALE VIBEVOICE_DEFAULT_VOICE \
       VIBEVOICE_ENGINE_ROOT VOICES_DIR HOST PORT LOG_LEVEL CORS_ENABLED \
       PYTHONPATH

# VIBEVOICE_MODEL is intentionally left unset — config.py picks the default
# based on VIBEVOICE_VARIANT (realtime -> VibeVoice-Realtime-0.5B,
# tts -> VibeVoice-1.5B). Users who want a specific checkpoint can export
# VIBEVOICE_MODEL explicitly.

if [ "$#" -eq 0 ]; then
  exec uvicorn app.server:app --host "$HOST" --port "$PORT" --log-level "$LOG_LEVEL"
fi
exec "$@"
