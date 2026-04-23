# vibevoice-open-tts

**English** · [中文](./README.zh.md)

OpenAI-compatible HTTP TTS service built on top of
[Microsoft VibeVoice](https://github.com/microsoft/VibeVoice). Ships as a
single CUDA container image on GHCR.

Implements the [Open TTS spec](https://github.com/OpenTTSGroup/open-tts-spec)
and exposes **two engine variants** selected at start time via
`VIBEVOICE_VARIANT`:

| variant | model | capabilities | notes |
|---|---|---|---|
| `realtime` (default) | `microsoft/VibeVoice-Realtime-0.5B` | `streaming=true`, `builtin_voices=true` | Low-latency streaming with pre-computed voice presets; no runtime cloning. |
| `tts` | `microsoft/VibeVoice-1.5B` | `clone=true`, `streaming=true` | High-quality long-form synthesis with runtime voice cloning from `.wav + .txt` pairs. |

### Endpoints (both variants)

- `GET  /healthz` — engine status, capabilities, concurrency snapshot
- `GET  /v1/audio/voices` — list voices
- `GET  /v1/audio/voices/preview?id=...` — reference audio (file voices only)
- `GET  /v1/audio/languages` — languages covered by the engine
- `POST /v1/audio/speech` — OpenAI-compatible synthesis
- `POST /v1/audio/realtime` — chunked streaming synthesis
- `POST /v1/audio/clone` — one-shot upload-based cloning (501 on `realtime`; available on `tts`)

Six output formats (`mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`); mono
`float32` encoded server-side at **24 kHz**.

## Quick start

### Realtime variant (default, low-latency builtin voices)

```bash
mkdir -p cache

docker run --rm --gpus all -p 8000:8000 \
  -v "$PWD/cache:/root/.cache" \
  ghcr.io/openttsgroup/vibevoice-open-tts:latest
```

First boot downloads `microsoft/VibeVoice-Realtime-0.5B` (~1.5 GB).

```bash
curl -s localhost:8000/healthz | jq
curl -X POST localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello from VibeVoice.","voice":"en-Wayne_man","response_format":"mp3"}' \
  -o out.mp3
```

### TTS variant (voice cloning)

```bash
mkdir -p voices cache
# Drop a 5–15 s reference WAV plus its transcript:
cp ~/my-ref.wav voices/alice.wav
echo "This is the transcript of the reference clip." > voices/alice.txt

docker run --rm --gpus all -p 8000:8000 \
  -v "$PWD/voices:/voices:ro" \
  -v "$PWD/cache:/root/.cache" \
  -e VIBEVOICE_VARIANT=tts \
  ghcr.io/openttsgroup/vibevoice-open-tts:latest
```

First boot downloads `microsoft/VibeVoice-1.5B` (~4 GB; needs ~8–12 GB
VRAM in fp16). Then:

```bash
curl -X POST localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello in my own voice.","voice":"file://alice","response_format":"mp3"}' \
  -o out.mp3

# Or upload audio directly:
curl -X POST localhost:8000/v1/audio/clone \
  -F 'audio=@my-ref.wav' \
  -F 'prompt_text=This is the transcript of the reference clip.' \
  -F 'input=Hello in my own voice.' \
  -o out.mp3
```

## Capabilities

| capability | `realtime` | `tts` | notes |
|---|---|---|---|
| `clone` | `false` | `true` | TTS variant extracts speaker embeddings from any `.wav` at request time. Realtime ships only pre-computed `.pt` prompts. |
| `streaming` | `true` | `true` | Chunked mp3/pcm/opus/aac via `POST /v1/audio/realtime`. |
| `design` | `false` | `false` | VibeVoice has no text-only voice design API. |
| `languages` | `true` | `true` | Realtime enumerates the preset locales; TTS reports `en` / `zh`. |
| `builtin_voices` | `true` | `false` | Realtime ships 25 `.pt` presets. TTS has none — supply `file://` voices. |

## Realtime built-in voices

The `realtime` image ships the 25 preset `.pt` files that accompany
VibeVoice-Realtime:

- English (production): `en-Carter_man`, `en-Davis_man`, `en-Emma_woman`, `en-Frank_man`, `en-Grace_woman`, `en-Mike_man`, `en-Wayne_man` (default)
- Experimental multilingual: `de-Spk0_man`, `de-Spk1_woman`, `fr-Spk0_man`, `fr-Spk1_woman`, `in-Samuel_man`, `it-Spk0_woman`, `it-Spk1_man`, `jp-Spk0_man`, `jp-Spk1_woman`, `kr-Spk0_woman`, `kr-Spk1_man`, `nl-Spk0_man`, `nl-Spk1_woman`, `pl-Spk0_man`, `pl-Spk1_woman`, `pt-Spk0_woman`, `pt-Spk1_man`, `sp-Spk0_woman`, `sp-Spk1_man`

## TTS voice directory

For the `tts` variant place `.wav` + `.txt` pairs under `${VOICES_DIR}`
(default `/voices`). Scan rules follow the Open TTS spec: a 5–15 s mono
`.wav` plus a matching `.txt` transcript per voice; optional `.yml`
provides metadata. Voices surface as `file://<stem>` in `GET /v1/audio/voices`.

## Environment variables

### Engine (prefixed `VIBEVOICE_`)

| variable | default | description |
|---|---|---|
| `VIBEVOICE_VARIANT` | `realtime` | `realtime` or `tts`. Picks the engine flavour. |
| `VIBEVOICE_MODEL` | *(auto)* | HuggingFace repo id or local path. Auto-defaults to `microsoft/VibeVoice-Realtime-0.5B` (realtime) or `microsoft/VibeVoice-1.5B` (tts). |
| `VIBEVOICE_DEVICE` | `auto` | `auto` / `cuda` / `cpu` / `mps`. |
| `VIBEVOICE_CUDA_INDEX` | `0` | GPU index when multiple are visible. |
| `VIBEVOICE_DTYPE` | `bfloat16` | `bfloat16` / `float16` / `float32`. Forced to `float32` on CPU / MPS. |
| `VIBEVOICE_ATTN_IMPL` | `auto` | `auto` / `flash_attention_2` / `sdpa` / `eager`. Auto-falls back to `sdpa` if flash-attn is unavailable. |
| `VIBEVOICE_INFERENCE_STEPS` | `5` | DDPM steps. Realtime demos use 5; 1.5B demos use 10. |
| `VIBEVOICE_CFG_SCALE` | `1.3` | Default classifier-free guidance scale. |
| `VIBEVOICE_DEFAULT_VOICE` | `en-Wayne_man` | Realtime fallback voice hint (informational). |
| `VIBEVOICE_VOICES_DIR` | *(unset)* | Override the realtime `.pt` preset directory. |
| `VIBEVOICE_REFRESH_NEGATIVE` | `true` | Passed to `model.generate(refresh_negative=...)` in streaming. |

### Service-level (no prefix)

| variable | default | description |
|---|---|---|
| `HOST` | `0.0.0.0` | |
| `PORT` | `8000` | |
| `LOG_LEVEL` | `info` | uvicorn log level |
| `VOICES_DIR` | `/voices` | scan root for `file://` voices (used by the `tts` variant) |
| `MAX_INPUT_CHARS` | `8000` | 413 above this |
| `DEFAULT_RESPONSE_FORMAT` | `mp3` | |
| `MAX_CONCURRENCY` | `1` | in-flight synthesis ceiling |
| `MAX_QUEUE_SIZE` | `0` | 0 = unbounded queue |
| `QUEUE_TIMEOUT` | `0` | seconds; 0 = unbounded wait |
| `MAX_AUDIO_BYTES` | `20971520` | upload limit for `/v1/audio/clone` (tts variant) |
| `CORS_ENABLED` | `false` | `true` mounts a `CORSMiddleware` that allows any origin / method / header on every endpoint (no credentials — see the [spec](https://github.com/OpenTTSGroup/open-tts-spec/blob/main/http-api-spec.md#37-cors)). |

## Compose

See [`docker/docker-compose.example.yml`](docker/docker-compose.example.yml).

## API request parameters

GET endpoints (`/healthz`, `/v1/audio/voices`, `/v1/audio/voices/preview`,
`/v1/audio/languages`) take no body and at most a single `id` query
parameter — see the
[Open TTS spec](https://github.com/OpenTTSGroup/open-tts-spec/blob/main/http-api-spec.md)
for their response shape.

The tables below describe the POST endpoints that accept a request body. The
**Status** column uses a fixed vocabulary:

- **required** — rejected with 422 if missing.
- **supported** — accepted and consumed by VibeVoice.
- **ignored** — accepted for OpenAI compatibility; has no effect.
- **conditional** — behaviour depends on variant or other fields; see notes.
- **extension** — VibeVoice-specific field, not part of the Open TTS spec.

### `POST /v1/audio/speech` (application/json)

| Field | Type | Default | Status | Notes |
|---|---|---|---|---|
| `model` | string | `null` | ignored | OpenAI compatibility only; any value is accepted and discarded. |
| `input` | string | — | required | 1..`MAX_INPUT_CHARS` chars. Empty ⇒ 422, over limit ⇒ 413. |
| `voice` | string | — | required | On `realtime`: a built-in preset id. On `tts`: `file://<id>` pointing at `${VOICES_DIR}/<id>.wav` + `.txt`. Cross-variant values return 422. |
| `response_format` | enum | `mp3` | supported | One of `mp3`/`opus`/`aac`/`flac`/`wav`/`pcm`. Global default overridden by `DEFAULT_RESPONSE_FORMAT`. |
| `speed` | float | `1.0` | ignored | Range `[0.25, 4.0]` is validated for compatibility; VibeVoice has no speed control and always renders at `1.0x`. |
| `instructions` | string \| null | `null` | ignored | Accepted for OpenAI compatibility; VibeVoice has no style-instruction API. |
| `cfg_scale` | float \| null | `null` | extension | Overrides `VIBEVOICE_CFG_SCALE` per call. Range `[0.1, 10.0]`. |

### `POST /v1/audio/clone` (multipart/form-data) — `tts` variant only

`501 Not Implemented` on the `realtime` variant.

| Field | Type | Default | Status | Notes |
|---|---|---|---|---|
| `audio` | file | — | required | Extension in `.wav/.mp3/.flac/.ogg/.opus/.m4a/.aac/.webm`; capped by `MAX_AUDIO_BYTES`. Processed in memory; never persisted. |
| `prompt_text` | string | — | required | Transcript of the reference clip. Empty ⇒ 422. |
| `input` | string | — | required | Same semantics as `/speech.input`. |
| `response_format` | string | `mp3` | supported | Same as `/speech`. |
| `speed` | float | `1.0` | ignored | Same as `/speech`. |
| `instructions` | string \| null | `null` | ignored | Same as `/speech`. |
| `cfg_scale` | float \| null | `null` | extension | Same as `/speech`. |
| `model` | string | `null` | ignored | OpenAI compatibility only. |

### `POST /v1/audio/realtime` (application/json)

Request body mirrors `/v1/audio/speech`. Divergences:

| Field | Status override | Notes |
|---|---|---|
| `response_format` | restricted | Only `mp3` / `pcm` / `opus` / `aac`. `flac` / `wav` return 422 before the stream starts. |

## Known limitations

- **Realtime variant can't clone**: sub-300 ms first-chunk latency costs
  the semantic tokenizer, so speaker embeddings are only available as
  pre-computed `.pt` presets. Switch to `VIBEVOICE_VARIANT=tts` for runtime
  cloning.
- **TTS variant is heavier**: VibeVoice-1.5B needs ~8–12 GB VRAM in fp16
  and has higher latency than the realtime variant. Use it for quality
  over speed.
- **Vendored inference code**: the TTS variant loads a
  `modeling_vibevoice_inference.py` that Microsoft removed from the
  upstream repo in September 2025. The file in
  [`app/vendored/`](app/vendored/modeling_vibevoice_inference.py) is a copy
  of the last public version, kept outside the submodule so it stays
  under our own git history; HF weights (`microsoft/VibeVoice-1.5B`) are
  still published at the time of writing.
- **English-first**: both variants are optimised for English. Realtime's
  multilingual presets (`de/fr/it/jp/kr/nl/pl/pt/sp`) are experimental;
  TTS-1.5B supports English and Chinese primarily.
- **`speed` / `instructions` / `flac`-`wav` streaming**: ignored with a
  warning — see the parameter tables above.
- **flash-attn** is best-effort during the build. If the wheel is
  incompatible with the host torch / CUDA combination the image falls
  back to SDPA at runtime. Force `VIBEVOICE_ATTN_IMPL=sdpa` to skip the
  probe.
- **Model weights**: the first boot downloads ~1.5 GB (realtime) or
  ~4 GB (tts) via HuggingFace Hub. Mount `/root/.cache` to persist them
  across container restarts.
