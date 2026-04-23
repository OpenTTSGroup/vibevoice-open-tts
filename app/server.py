from __future__ import annotations

import logging
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse

from app.audio import CONTENT_TYPES, STREAMABLE_FORMATS, StreamEncoder, encode
from app.concurrency import ConcurrencyLimiter
from app.config import Settings, get_settings
from app.schemas import (
    Capabilities,
    HealthResponse,
    Language,
    LanguagesResponse,
    RealtimeRequest,
    SpeechRequest,
    VoiceInfo,
    VoiceListResponse,
)
from app.voices import FILE_VOICE_PREFIX, Voice, VoiceCatalog

log = logging.getLogger(__name__)

CLONE_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm"}
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper())

    app.state.settings = settings
    app.state.catalog = VoiceCatalog(settings.voices_path)
    app.state.limiter = ConcurrencyLimiter(
        settings.max_concurrency,
        settings.max_queue_size,
        settings.queue_timeout,
    )
    app.state.engine = None
    app.state.capabilities = Capabilities(
        clone=False, streaming=False, design=False, languages=False, builtin_voices=False
    )

    from app.engine import build_engine

    try:
        engine = build_engine(settings)
    except Exception:
        log.exception("failed to load VibeVoice engine")
        raise

    app.state.engine = engine
    app.state.capabilities = engine.capabilities

    log.info(
        "engine ready: variant=%s model=%s device=%s dtype=%s sample_rate=%d "
        "capabilities=%s",
        engine.variant,
        engine.model_id,
        engine.device,
        engine.dtype_str,
        engine.sample_rate,
        engine.capabilities.model_dump(),
    )

    yield


app = FastAPI(title="vibevoice-open-tts", version="1.0.0", lifespan=lifespan)

if get_settings().cors_enabled:
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )


# ---------------------------------------------------------------------------
# Helpers


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _engine(request: Request):
    engine = request.app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="engine loading")
    return engine


def _limiter(request: Request) -> ConcurrencyLimiter:
    return request.app.state.limiter


def _capabilities(request: Request) -> Capabilities:
    return request.app.state.capabilities


def _catalog(request: Request) -> VoiceCatalog:
    return request.app.state.catalog


def _resolve_format(fmt: Optional[str], settings: Settings) -> str:
    chosen = fmt or settings.default_response_format
    if chosen not in CONTENT_TYPES:
        raise HTTPException(
            status_code=422, detail=f"unsupported response_format: {chosen}"
        )
    return chosen


def _validate_text(text: str, limit: int) -> None:
    if len(text) == 0:
        raise HTTPException(status_code=422, detail="input must not be empty")
    if len(text) > limit:
        raise HTTPException(status_code=413, detail=f"input exceeds {limit} chars")


def _resolve_voice(
    voice: str, request: Request
) -> tuple[str, Optional[Voice]]:
    caps = _capabilities(request)
    if voice.startswith(FILE_VOICE_PREFIX):
        if not caps.clone:
            raise HTTPException(
                status_code=422,
                detail="file:// voices not supported by this variant (use a built-in voice)",
            )
        found = _catalog(request).get(voice)
        if found is None:
            raise HTTPException(status_code=404, detail=f"voice '{voice}' not found")
        return "clone", found

    for scheme in ("http://", "https://", "s3://"):
        if voice.startswith(scheme):
            raise HTTPException(
                status_code=501, detail="remote voice URIs not supported"
            )

    if not caps.builtin_voices:
        raise HTTPException(
            status_code=422,
            detail="voice must use 'file://' prefix for clone-only variants",
        )
    engine = _engine(request)
    if not engine.voice_exists(voice):
        raise HTTPException(status_code=404, detail=f"voice '{voice}' not found")
    return "builtin", None


# ---------------------------------------------------------------------------
# Endpoints


@app.get("/healthz", response_model=HealthResponse)
async def healthz(request: Request) -> HealthResponse:
    settings = _settings(request)
    engine = request.app.state.engine
    caps = _capabilities(request)
    limiter = _limiter(request)

    if engine is None:
        return HealthResponse(
            status="loading",
            model=settings.resolved_model,
            sample_rate=0,
            capabilities=caps,
            concurrency=limiter.snapshot(),
        )

    return HealthResponse(
        status="ok",
        model=engine.model_id,
        sample_rate=engine.sample_rate,
        capabilities=caps,
        device=engine.device,
        dtype=engine.dtype_str,
        concurrency=limiter.snapshot(),
    )


@app.get("/v1/audio/voices", response_model=VoiceListResponse)
async def list_voices(request: Request) -> VoiceListResponse:
    engine = request.app.state.engine
    caps = _capabilities(request)
    voices: list[VoiceInfo] = []

    if caps.builtin_voices and engine is not None:
        for voice_id in engine.builtin_voices_list:
            metadata = engine.get_voice_metadata(voice_id) or None
            voices.append(
                VoiceInfo(
                    id=voice_id,
                    preview_url=None,
                    prompt_text=None,
                    metadata=metadata,
                )
            )

    for v in _catalog(request).list():
        voices.append(
            VoiceInfo(
                id=v.uri,
                preview_url=f"/v1/audio/voices/preview?id={quote(v.id, safe='')}",
                prompt_text=v.prompt_text,
                metadata=v.metadata,
            )
        )

    return VoiceListResponse(voices=voices)


@app.get("/v1/audio/voices/preview")
async def voice_preview(id: str, request: Request) -> FileResponse:
    voice = _catalog(request).get(id)
    if voice is None:
        raise HTTPException(status_code=404, detail=f"voice '{id}' not found")
    return FileResponse(
        voice.wav_path,
        media_type="audio/wav",
        filename=f"{voice.id}.wav",
    )


@app.get("/v1/audio/languages", response_model=LanguagesResponse)
async def languages(request: Request) -> LanguagesResponse:
    engine = _engine(request)
    return LanguagesResponse(
        languages=[Language(key=k, name=n) for k, n in engine.list_languages()]
    )


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest, request: Request) -> Response:
    settings = _settings(request)
    engine = _engine(request)

    _validate_text(req.input, settings.max_input_chars)
    fmt = _resolve_format(req.response_format, settings)
    kind, voice_obj = _resolve_voice(req.voice, request)

    async with _limiter(request).acquire():
        try:
            if kind == "clone":
                assert voice_obj is not None
                samples = await engine.synthesize_clone(
                    req.input,
                    ref_audio=str(voice_obj.wav_path),
                    ref_text=voice_obj.prompt_text,
                    ref_mtime=voice_obj.mtime,
                    instructions=req.instructions,
                    speed=req.speed,
                    cfg_scale=req.cfg_scale,
                )
            else:
                samples = await engine.synthesize_builtin(
                    req.input,
                    voice=req.voice,
                    instructions=req.instructions,
                    speed=req.speed,
                    cfg_scale=req.cfg_scale,
                )
        except HTTPException:
            raise
        except Exception as exc:
            log.exception("inference failed")
            raise HTTPException(status_code=500, detail=f"inference failed: {exc}")

        try:
            body, ctype = encode(samples, engine.sample_rate, fmt)
        except Exception as exc:
            log.exception("encoding failed")
            raise HTTPException(status_code=500, detail=f"encoding failed: {exc}")

    return Response(content=body, media_type=ctype)


@app.post("/v1/audio/clone")
async def clone(
    request: Request,
    audio: UploadFile = File(...),
    prompt_text: str = Form(...),
    input: str = Form(...),
    response_format: Optional[str] = Form(None),
    speed: float = Form(1.0),
    instructions: Optional[str] = Form(None),
    cfg_scale: Optional[float] = Form(None),
    model: Optional[str] = Form(None),  # noqa: ARG001 — accepted for compat
) -> Response:
    caps = _capabilities(request)
    if not caps.clone:
        raise HTTPException(
            status_code=501,
            detail="clone endpoint not supported by this variant",
        )

    settings = _settings(request)
    engine = _engine(request)

    if not 0.25 <= speed <= 4.0:
        raise HTTPException(status_code=422, detail="speed must be in [0.25, 4.0]")
    if not prompt_text.strip():
        raise HTTPException(status_code=422, detail="prompt_text must not be empty")
    _validate_text(input, settings.max_input_chars)
    fmt = _resolve_format(response_format, settings)

    suffix = Path(audio.filename or "").suffix.lower() or ".wav"
    if suffix not in CLONE_AUDIO_EXTS:
        raise HTTPException(
            status_code=415, detail=f"audio format not supported: {suffix}"
        )

    tmp_dir = Path(tempfile.gettempdir()) / "vibevoice-open-tts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{uuid.uuid4().hex}{suffix}"

    size = 0
    try:
        with tmp.open("wb") as dest:
            while True:
                chunk = await audio.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_audio_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"audio exceeds {settings.max_audio_bytes} bytes",
                    )
                dest.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="audio file is empty")

        async with _limiter(request).acquire():
            try:
                samples = await engine.synthesize_clone(
                    input,
                    ref_audio=str(tmp),
                    ref_text=prompt_text,
                    ref_mtime=None,
                    instructions=instructions,
                    speed=speed,
                    cfg_scale=cfg_scale,
                )
            except HTTPException:
                raise
            except Exception as exc:
                log.exception("clone inference failed")
                raise HTTPException(
                    status_code=500, detail=f"inference failed: {exc}"
                )

            try:
                body, ctype = encode(samples, engine.sample_rate, fmt)
            except Exception as exc:
                log.exception("clone encoding failed")
                raise HTTPException(
                    status_code=500, detail=f"encoding failed: {exc}"
                )

        return Response(content=body, media_type=ctype)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:  # pragma: no cover
            log.warning("failed to unlink temp file %s", tmp)


@app.post("/v1/audio/realtime")
async def realtime(req: RealtimeRequest, request: Request) -> StreamingResponse:
    settings = _settings(request)
    engine = _engine(request)
    caps = _capabilities(request)
    if not caps.streaming:
        raise HTTPException(
            status_code=501,
            detail="streaming endpoint not supported by this variant",
        )

    _validate_text(req.input, settings.max_input_chars)
    fmt = _resolve_format(req.response_format, settings)
    if fmt not in STREAMABLE_FORMATS:
        raise HTTPException(
            status_code=422,
            detail=f"response_format '{fmt}' is not supported in realtime",
        )

    kind, voice_obj = _resolve_voice(req.voice, request)
    limiter = _limiter(request)

    async def _stream():
        async with limiter.acquire():
            encoder = StreamEncoder(engine.sample_rate, fmt)
            try:
                if kind == "clone":
                    assert voice_obj is not None
                    async_iter = engine.synthesize_realtime(
                        req.input,
                        kind="clone",
                        ref_audio=str(voice_obj.wav_path),
                        ref_text=voice_obj.prompt_text,
                        ref_mtime=voice_obj.mtime,
                        instructions=req.instructions,
                        speed=req.speed,
                        cfg_scale=req.cfg_scale,
                    )
                else:
                    async_iter = engine.synthesize_realtime(
                        req.input,
                        kind="builtin",
                        voice=req.voice,
                        instructions=req.instructions,
                        speed=req.speed,
                        cfg_scale=req.cfg_scale,
                    )

                async for chunk in async_iter:
                    piece = encoder.encode(chunk)
                    if piece:
                        yield piece
                tail = encoder.flush()
                if tail:
                    yield tail
            except Exception:
                log.exception("realtime stream failed mid-flight")
                try:
                    encoder.flush()
                except Exception:  # pragma: no cover
                    pass
                return

    return StreamingResponse(_stream(), media_type=CONTENT_TYPES[fmt])
