from __future__ import annotations

import asyncio
import copy
import glob
import logging
import os
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Optional

import numpy as np

from app.config import Settings
from app.schemas import Capabilities


log = logging.getLogger(__name__)


# VibeVoice emits audio at 24 kHz (both Realtime-0.5B and 1.5B variants).
SAMPLE_RATE = 24_000


LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "it": "Italian",
    "jp": "Japanese",
    "kr": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "sp": "Spanish",
    "in": "English (Indian)",
    "zh": "Chinese",
}


CAPABILITIES_BY_VARIANT: dict[str, Capabilities] = {
    "realtime": Capabilities(
        clone=False,
        streaming=True,
        design=False,
        languages=True,
        builtin_voices=True,
    ),
    "tts": Capabilities(
        clone=True,
        streaming=True,
        design=False,
        languages=True,
        builtin_voices=False,
    ),
}


# ---------------------------------------------------------------------------
# Shared helpers


def _resolve_model_dir(repo_or_path: str) -> str:
    if os.path.isdir(repo_or_path):
        return repo_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_or_path)


def _torch_dtype(dtype_str: str):
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_str]


def _chunk_to_ndarray(item: Any) -> np.ndarray:
    import torch

    if torch.is_tensor(item):
        arr = item.detach().cpu().to(torch.float32).numpy()
    else:
        arr = np.asarray(item, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = arr / peak
    return arr.astype(np.float32, copy=False)


def _tensor_outputs_to_ndarray(tensor) -> np.ndarray:
    import torch

    if torch.is_tensor(tensor):
        arr = tensor.detach().cpu().to(torch.float32).numpy()
    else:
        arr = np.asarray(tensor, dtype=np.float32)
    return arr.reshape(-1).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Base engine


class BaseTTSEngine:
    """Common interface implemented by realtime and long-form variants."""

    variant: str = "base"
    _model_id: str
    _device: str
    _dtype_str: str

    # Public attributes shared by all variants.
    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES_BY_VARIANT[self.variant]

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype_str(self) -> str:
        return self._dtype_str

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def model_id(self) -> str:
        return self._model_id

    # Per-variant data. Defaults below are suitable for long-form (no presets).
    @property
    def builtin_voices_list(self) -> list[str]:
        return []

    def voice_exists(self, voice_id: str) -> bool:
        return False

    def get_voice_metadata(self, voice_id: str) -> dict[str, Any]:
        return {}

    def list_languages(self) -> list[tuple[str, str]]:
        return []

    # Synthesis hooks — each variant implements the relevant ones.
    async def synthesize_builtin(
        self, text: str, *, voice: str, **kwargs
    ) -> np.ndarray:
        raise NotImplementedError

    async def synthesize_clone(
        self,
        text: str,
        *,
        ref_audio: str,
        ref_text: str,
        ref_mtime: Optional[float] = None,
        **kwargs,
    ) -> np.ndarray:
        raise NotImplementedError

    async def synthesize_realtime(
        self,
        text: str,
        *,
        kind: str,
        voice: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        ref_mtime: Optional[float] = None,
        **kwargs,
    ) -> AsyncIterator[np.ndarray]:
        raise NotImplementedError
        yield  # pragma: no cover - keeps this method a generator


# ---------------------------------------------------------------------------
# Realtime variant (VibeVoice-Realtime-0.5B; pre-computed .pt voice prompts)


def _find_realtime_voices_root(override: Optional[str]) -> Path:
    """Locate the ``.pt`` preset directory for the realtime variant."""
    if override:
        return Path(override)

    env_root = os.environ.get("VIBEVOICE_ENGINE_ROOT")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "demo" / "voices" / "streaming_model")
    candidates.append(Path("/opt/api/engine/demo/voices/streaming_model"))
    here = Path(__file__).resolve()
    candidates.append(here.parents[1] / "engine" / "demo" / "voices" / "streaming_model")
    try:
        import vibevoice

        pkg_root = Path(vibevoice.__file__).resolve().parent.parent
        candidates.append(pkg_root / "demo" / "voices" / "streaming_model")
    except Exception:  # pragma: no cover
        pass
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]


def _parse_realtime_voice_metadata(voice_id: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    lang_code: Optional[str] = None
    rest = voice_id
    if "-" in voice_id:
        prefix, remainder = voice_id.split("-", 1)
        if prefix in LANGUAGE_NAMES:
            lang_code = prefix
            rest = remainder
    if lang_code is not None:
        metadata["language"] = lang_code
    name = rest
    gender: Optional[str] = None
    for suffix, label in (("_man", "male"), ("_woman", "female")):
        if rest.endswith(suffix):
            name = rest[: -len(suffix)]
            gender = label
            break
    metadata["name"] = name
    if gender is not None:
        metadata["gender"] = gender
    return metadata


class RealtimeEngine(BaseTTSEngine):
    """VibeVoice-Realtime-0.5B streaming engine.

    Uses pre-computed KV-cache presets (``.pt`` files) as voice prompts and
    emits audio via :class:`AudioStreamer` during ``generate()``.
    """

    variant = "realtime"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device = settings.resolved_device
        self._dtype_str = settings.resolved_dtype
        self._attn_impl = settings.resolved_attn_impl
        self._model_id = settings.resolved_model

        import torch

        self._torch_device = torch.device(self._device)
        self._processor, self._model = self._load_model()

        voices_root = _find_realtime_voices_root(settings.vibevoice_voices_dir)
        self._voices_root = voices_root
        self._voices: dict[str, Path] = self._discover_voices(voices_root)
        if not self._voices:
            log.warning(
                "no realtime voice presets (.pt) found under %s",
                voices_root,
            )

        self._cache_lock = threading.Lock()
        self._cache: dict[str, object] = {}

        log.info(
            "VibeVoice realtime engine ready: device=%s dtype=%s attn=%s presets=%d",
            self._device,
            self._dtype_str,
            self._attn_impl,
            len(self._voices),
        )

    # -- properties -----------------------------------------------------

    @property
    def builtin_voices_list(self) -> list[str]:
        return sorted(self._voices.keys())

    def voice_exists(self, voice_id: str) -> bool:
        return voice_id in self._voices

    def get_voice_metadata(self, voice_id: str) -> dict[str, Any]:
        return _parse_realtime_voice_metadata(voice_id)

    def list_languages(self) -> list[tuple[str, str]]:
        codes: set[str] = set()
        for vid in self._voices:
            if "-" in vid:
                prefix = vid.split("-", 1)[0]
                if prefix in LANGUAGE_NAMES:
                    codes.add(prefix)
        ordered: list[tuple[str, str]] = []
        if "en" in codes:
            ordered.append(("en", LANGUAGE_NAMES["en"]))
            codes.remove("en")
        for code in sorted(codes):
            ordered.append((code, LANGUAGE_NAMES[code]))
        return ordered

    # -- model loading --------------------------------------------------

    def _load_model(self):
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (
            VibeVoiceStreamingForConditionalGenerationInference,
        )
        from vibevoice.processor.vibevoice_streaming_processor import (
            VibeVoiceStreamingProcessor,
        )

        model_dir = _resolve_model_dir(self._model_id)
        log.info("loading VibeVoice Realtime processor from %s", model_dir)
        processor = VibeVoiceStreamingProcessor.from_pretrained(model_dir)

        torch_dtype = _torch_dtype(self._dtype_str)

        def _load(attn_impl: str):
            if self._device == "mps":
                mdl = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                    model_dir,
                    torch_dtype=torch_dtype,
                    attn_implementation=attn_impl,
                    device_map=None,
                )
                mdl.to("mps")
                return mdl
            return VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_dir,
                torch_dtype=torch_dtype,
                device_map=self._device,
                attn_implementation=attn_impl,
            )

        try:
            model = _load(self._attn_impl)
        except Exception as exc:
            if self._attn_impl == "flash_attention_2":
                log.warning("flash_attention_2 unavailable (%s); retrying with sdpa", exc)
                self._attn_impl = "sdpa"
                model = _load("sdpa")
            else:
                raise

        model.eval()
        try:
            model.model.noise_scheduler = model.model.noise_scheduler.from_config(
                model.model.noise_scheduler.config,
                algorithm_type="sde-dpmsolver++",
                beta_schedule="squaredcos_cap_v2",
            )
        except Exception:
            log.exception("failed to reconfigure noise_scheduler; continuing with default")
        model.set_ddpm_inference_steps(num_steps=self._settings.vibevoice_inference_steps)
        return processor, model

    # -- voice caching --------------------------------------------------

    @staticmethod
    def _discover_voices(root: Path) -> dict[str, Path]:
        if not root.exists():
            return {}
        presets: dict[str, Path] = {}
        for path in sorted(glob.glob(str(root / "**" / "*.pt"), recursive=True)):
            p = Path(path)
            presets[p.stem] = p
        return presets

    def _load_cached_prompt(self, voice_id: str) -> object:
        import torch

        with self._cache_lock:
            cached = self._cache.get(voice_id)
            if cached is not None:
                return cached
        path = self._voices.get(voice_id)
        if path is None:
            raise KeyError(voice_id)
        log.info("loading voice preset %s from %s", voice_id, path)
        cached = torch.load(path, map_location=self._torch_device, weights_only=False)
        with self._cache_lock:
            self._cache[voice_id] = cached
        return cached

    # -- inputs ---------------------------------------------------------

    def _prepare_inputs(self, text: str, prefilled: object) -> dict[str, Any]:
        import torch

        processed = self._processor.process_input_with_cached_prompt(
            text=text.strip(),
            cached_prompt=prefilled,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        prepared: dict[str, Any] = {}
        for key, value in processed.items():
            if torch.is_tensor(value):
                prepared[key] = value.to(self._torch_device)
            else:
                prepared[key] = value
        return prepared

    # -- synthesis ------------------------------------------------------

    async def synthesize_builtin(
        self,
        text: str,
        *,
        voice: str,
        instructions: Optional[str] = None,
        speed: float = 1.0,
        cfg_scale: Optional[float] = None,
        **_: object,
    ) -> np.ndarray:
        if instructions:
            log.warning("instructions ignored: VibeVoice-Realtime has no instruct API")
        if speed != 1.0:
            log.warning("speed != 1.0 ignored: VibeVoice-Realtime has no speed control")

        if voice not in self._voices:
            raise KeyError(voice)
        prefilled = self._load_cached_prompt(voice)
        cfg = cfg_scale if cfg_scale is not None else self._settings.vibevoice_cfg_scale

        def _run() -> np.ndarray:
            inputs = self._prepare_inputs(text, prefilled)
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg,
                tokenizer=self._processor.tokenizer,
                generation_config={"do_sample": False},
                verbose=False,
                all_prefilled_outputs=copy.deepcopy(prefilled),
            )
            if not outputs.speech_outputs or outputs.speech_outputs[0] is None:
                return np.zeros(0, dtype=np.float32)
            return _tensor_outputs_to_ndarray(outputs.speech_outputs[0])

        return await asyncio.to_thread(_run)

    async def synthesize_realtime(
        self,
        text: str,
        *,
        kind: str = "builtin",
        voice: Optional[str] = None,
        instructions: Optional[str] = None,
        speed: float = 1.0,
        cfg_scale: Optional[float] = None,
        **_: object,
    ) -> AsyncIterator[np.ndarray]:
        if kind != "builtin":
            raise ValueError("realtime variant only supports builtin voices")
        if instructions:
            log.warning("instructions ignored in streaming: VibeVoice-Realtime has no instruct API")
        if speed != 1.0:
            log.warning("speed != 1.0 ignored in streaming: VibeVoice-Realtime has no speed control")

        if voice is None or voice not in self._voices:
            raise KeyError(voice)
        prefilled = self._load_cached_prompt(voice)
        cfg = cfg_scale if cfg_scale is not None else self._settings.vibevoice_cfg_scale

        from vibevoice.modular.streamer import AudioStreamer

        inputs = self._prepare_inputs(text, prefilled)
        audio_streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=None)
        stop_event = threading.Event()
        errors: list[BaseException] = []

        def _producer() -> None:
            try:
                self._model.generate(
                    **inputs,
                    max_new_tokens=None,
                    cfg_scale=cfg,
                    tokenizer=self._processor.tokenizer,
                    generation_config={"do_sample": False},
                    audio_streamer=audio_streamer,
                    stop_check_fn=stop_event.is_set,
                    verbose=False,
                    refresh_negative=self._settings.vibevoice_refresh_negative,
                    all_prefilled_outputs=copy.deepcopy(prefilled),
                )
            except BaseException as exc:  # pragma: no cover - surfaced via stream
                log.exception("VibeVoice streaming producer failed")
                errors.append(exc)
                audio_streamer.end()

        thread = threading.Thread(
            target=_producer, name="vibevoice-realtime-stream", daemon=True
        )
        thread.start()

        async for chunk in _drain_audio_streamer(audio_streamer, thread, stop_event, errors):
            yield chunk


# ---------------------------------------------------------------------------
# Long-form variant (VibeVoice-1.5B / Large; voice cloning from wav)


class LongFormEngine(BaseTTSEngine):
    """VibeVoice-1.5B / Large engine supporting runtime voice cloning."""

    variant = "tts"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device = settings.resolved_device
        self._dtype_str = settings.resolved_dtype
        self._attn_impl = settings.resolved_attn_impl
        self._model_id = settings.resolved_model

        import torch

        self._torch_device = torch.device(self._device)
        self._processor, self._model = self._load_model()

        log.info(
            "VibeVoice TTS engine ready: device=%s dtype=%s attn=%s model=%s",
            self._device,
            self._dtype_str,
            self._attn_impl,
            self._model_id,
        )

    # -- properties -----------------------------------------------------

    def list_languages(self) -> list[tuple[str, str]]:
        # VibeVoice-1.5B is trained predominantly on English and Chinese.
        return [("en", "English"), ("zh", "Chinese")]

    # -- model loading --------------------------------------------------

    def _load_model(self):
        # Long-form inference class lives in our own package because the
        # upstream submodule no longer ships it — see app/vendored/__init__.py.
        from app.vendored.modeling_vibevoice_inference import (
            VibeVoiceForConditionalGenerationInference,
        )
        from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

        model_dir = _resolve_model_dir(self._model_id)
        log.info("loading VibeVoice TTS processor from %s", model_dir)
        processor = VibeVoiceProcessor.from_pretrained(model_dir)

        torch_dtype = _torch_dtype(self._dtype_str)

        def _load(attn_impl: str):
            if self._device == "mps":
                mdl = VibeVoiceForConditionalGenerationInference.from_pretrained(
                    model_dir,
                    torch_dtype=torch_dtype,
                    attn_implementation=attn_impl,
                    device_map=None,
                )
                mdl.to("mps")
                return mdl
            return VibeVoiceForConditionalGenerationInference.from_pretrained(
                model_dir,
                torch_dtype=torch_dtype,
                device_map=self._device,
                attn_implementation=attn_impl,
            )

        try:
            model = _load(self._attn_impl)
        except Exception as exc:
            if self._attn_impl == "flash_attention_2":
                log.warning("flash_attention_2 unavailable (%s); retrying with sdpa", exc)
                self._attn_impl = "sdpa"
                model = _load("sdpa")
            else:
                raise

        model.eval()
        model.set_ddpm_inference_steps(num_steps=self._settings.vibevoice_inference_steps)
        return processor, model

    # -- inputs ---------------------------------------------------------

    @staticmethod
    def _wrap_single_speaker(text: str) -> str:
        """VibeVoice-1.5B expects 'Speaker N:' labels; force single-speaker."""
        stripped = text.strip()
        lower = stripped.lower()
        if lower.startswith("speaker"):
            # Respect caller-provided multi-speaker scripts.
            return stripped
        return f"Speaker 1: {stripped}"

    def _prepare_inputs(self, text: str, ref_audio: str) -> dict[str, Any]:
        import torch

        script = self._wrap_single_speaker(text)
        processed = self._processor(
            text=[script],
            voice_samples=[[ref_audio]],
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        prepared: dict[str, Any] = {}
        for key, value in processed.items():
            if torch.is_tensor(value):
                prepared[key] = value.to(self._torch_device)
            else:
                prepared[key] = value
        return prepared

    # -- synthesis ------------------------------------------------------

    async def synthesize_clone(
        self,
        text: str,
        *,
        ref_audio: str,
        ref_text: str,
        ref_mtime: Optional[float] = None,
        instructions: Optional[str] = None,
        speed: float = 1.0,
        cfg_scale: Optional[float] = None,
        **_: object,
    ) -> np.ndarray:
        if instructions:
            log.warning("instructions ignored: VibeVoice has no instruct API")
        if speed != 1.0:
            log.warning("speed != 1.0 ignored: VibeVoice has no speed control")

        cfg = cfg_scale if cfg_scale is not None else self._settings.vibevoice_cfg_scale

        def _run() -> np.ndarray:
            inputs = self._prepare_inputs(text, ref_audio)
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg,
                tokenizer=self._processor.tokenizer,
                generation_config={"do_sample": False},
                verbose=False,
            )
            if not outputs.speech_outputs or outputs.speech_outputs[0] is None:
                return np.zeros(0, dtype=np.float32)
            return _tensor_outputs_to_ndarray(outputs.speech_outputs[0])

        return await asyncio.to_thread(_run)

    async def synthesize_realtime(
        self,
        text: str,
        *,
        kind: str = "clone",
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        ref_mtime: Optional[float] = None,
        instructions: Optional[str] = None,
        speed: float = 1.0,
        cfg_scale: Optional[float] = None,
        **_: object,
    ) -> AsyncIterator[np.ndarray]:
        if kind != "clone":
            raise ValueError("tts variant only supports cloned voices (file://)")
        if ref_audio is None:
            raise ValueError("ref_audio is required for tts variant")
        if instructions:
            log.warning("instructions ignored in streaming: VibeVoice has no instruct API")
        if speed != 1.0:
            log.warning("speed != 1.0 ignored in streaming: VibeVoice has no speed control")

        cfg = cfg_scale if cfg_scale is not None else self._settings.vibevoice_cfg_scale

        from vibevoice.modular.streamer import AudioStreamer

        inputs = self._prepare_inputs(text, ref_audio)
        audio_streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=None)
        stop_event = threading.Event()
        errors: list[BaseException] = []

        def _producer() -> None:
            try:
                self._model.generate(
                    **inputs,
                    max_new_tokens=None,
                    cfg_scale=cfg,
                    tokenizer=self._processor.tokenizer,
                    generation_config={"do_sample": False},
                    audio_streamer=audio_streamer,
                    stop_check_fn=stop_event.is_set,
                    verbose=False,
                    refresh_negative=self._settings.vibevoice_refresh_negative,
                )
            except BaseException as exc:  # pragma: no cover
                log.exception("VibeVoice TTS streaming producer failed")
                errors.append(exc)
                audio_streamer.end()

        thread = threading.Thread(
            target=_producer, name="vibevoice-tts-stream", daemon=True
        )
        thread.start()

        async for chunk in _drain_audio_streamer(audio_streamer, thread, stop_event, errors):
            yield chunk


# ---------------------------------------------------------------------------
# Shared streaming drain helper


async def _drain_audio_streamer(
    audio_streamer,
    thread: threading.Thread,
    stop_event: threading.Event,
    errors: list[BaseException],
) -> AsyncIterator[np.ndarray]:
    stream: Iterable = audio_streamer.get_stream(0)

    async def _next_chunk(iterator) -> Optional[np.ndarray]:
        sentinel = object()

        def _pull():
            try:
                return next(iterator)
            except StopIteration:
                return sentinel

        item = await asyncio.to_thread(_pull)
        if item is sentinel:
            return None
        return _chunk_to_ndarray(item)

    try:
        iterator = iter(stream)
        while True:
            chunk = await _next_chunk(iterator)
            if chunk is None:
                break
            if chunk.size == 0:
                continue
            yield chunk
    finally:
        stop_event.set()
        audio_streamer.end()
        await asyncio.to_thread(thread.join)
        if errors:
            raise errors[0]


# ---------------------------------------------------------------------------
# Factory


def build_engine(settings: Settings) -> BaseTTSEngine:
    variant = settings.vibevoice_variant
    if variant == "tts":
        return LongFormEngine(settings)
    if variant == "realtime":
        return RealtimeEngine(settings)
    raise ValueError(f"unknown VIBEVOICE_VARIANT: {variant}")
