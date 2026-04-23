from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_REALTIME_MODEL = "microsoft/VibeVoice-Realtime-0.5B"
DEFAULT_TTS_MODEL = "microsoft/VibeVoice-1.5B"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=None,
        case_sensitive=False,
        extra="ignore",
    )

    # --- Engine (VIBEVOICE_* prefix) -----------------------------------------
    vibevoice_variant: Literal["realtime", "tts"] = Field(
        default="realtime",
        description=(
            "Engine variant. 'realtime' = streaming-only VibeVoice-Realtime-0.5B "
            "with pre-computed voice presets (low latency, no cloning). "
            "'tts' = VibeVoice-1.5B / Large long-form model with voice cloning."
        ),
    )
    vibevoice_model: Optional[str] = Field(
        default=None,
        description=(
            "HuggingFace repo id or local path. When unset, defaults to "
            f"'{DEFAULT_REALTIME_MODEL}' for variant=realtime and "
            f"'{DEFAULT_TTS_MODEL}' for variant=tts."
        ),
    )
    vibevoice_device: Literal["auto", "cuda", "cpu", "mps"] = Field(
        default="auto",
        description="Inference device. 'auto' prefers CUDA, then MPS, then CPU.",
    )
    vibevoice_cuda_index: int = Field(default=0, ge=0)
    vibevoice_dtype: Literal["bfloat16", "float16", "float32"] = Field(
        default="bfloat16",
        description="Torch dtype. CPU / MPS fall back to float32 automatically.",
    )
    vibevoice_attn_impl: Literal["auto", "flash_attention_2", "sdpa", "eager"] = Field(
        default="auto",
        description="attn_implementation for from_pretrained; 'auto' => flash_attention_2 on CUDA else sdpa.",
    )
    vibevoice_inference_steps: int = Field(
        default=5,
        ge=1,
        le=50,
        description="DDPM inference steps. Realtime demos use 5; 1.5B demos use 10.",
    )
    vibevoice_cfg_scale: float = Field(
        default=1.3,
        ge=0.1,
        le=10.0,
        description="Default classifier-free guidance scale (1.3 for 1.5B, 1.5 for realtime).",
    )
    vibevoice_default_voice: str = Field(
        default="en-Wayne_man",
        description="Realtime-variant fallback voice. Ignored by tts variant.",
    )
    vibevoice_voices_dir: Optional[str] = Field(
        default=None,
        description="Override path to the realtime .pt preset directory.",
    )
    vibevoice_refresh_negative: bool = Field(
        default=True,
        description="Passed to model.generate in streaming mode.",
    )

    # --- Service-level (no prefix) -------------------------------------------
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "info"
    voices_dir: str = "/voices"
    max_input_chars: int = Field(default=8000, ge=1)
    default_response_format: Literal[
        "mp3", "opus", "aac", "flac", "wav", "pcm"
    ] = "mp3"
    max_concurrency: int = Field(default=1, ge=1)
    max_queue_size: int = Field(default=0, ge=0)
    queue_timeout: float = Field(default=0.0, ge=0.0)
    max_audio_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    cors_enabled: bool = False

    @property
    def voices_path(self) -> Path:
        return Path(self.voices_dir)

    @property
    def resolved_model(self) -> str:
        if self.vibevoice_model:
            return self.vibevoice_model
        return (
            DEFAULT_TTS_MODEL
            if self.vibevoice_variant == "tts"
            else DEFAULT_REALTIME_MODEL
        )

    @property
    def resolved_device(self) -> str:
        import torch

        requested = self.vibevoice_device
        if requested == "cpu":
            return "cpu"
        if requested == "mps":
            if torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        if requested == "cuda":
            return f"cuda:{self.vibevoice_cuda_index}"

        # auto
        if torch.cuda.is_available():
            return f"cuda:{self.vibevoice_cuda_index}"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @property
    def resolved_dtype(self) -> str:
        device = self.resolved_device
        if device == "cpu" or device == "mps":
            return "float32"
        return self.vibevoice_dtype

    @property
    def resolved_attn_impl(self) -> str:
        device = self.resolved_device
        if self.vibevoice_attn_impl != "auto":
            return self.vibevoice_attn_impl
        if device.startswith("cuda"):
            return "flash_attention_2"
        return "sdpa"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
