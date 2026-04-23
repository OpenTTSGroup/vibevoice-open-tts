# vibevoice-open-tts

[English](./README.md) · **中文**

基于 [Microsoft VibeVoice](https://github.com/microsoft/VibeVoice)
的 OpenAI 兼容 HTTP TTS 服务，单镜像发布到 GHCR。

遵循 [Open TTS 规范](https://github.com/OpenTTSGroup/open-tts-spec)，
启动时通过 `VIBEVOICE_VARIANT` 环境变量选择 **两种引擎变体**：

| variant | 模型 | 能力 | 说明 |
|---|---|---|---|
| `realtime`（默认） | `microsoft/VibeVoice-Realtime-0.5B` | `streaming=true`、`builtin_voices=true` | 预计算音色预设，低延迟流式；不支持运行时克隆。 |
| `tts` | `microsoft/VibeVoice-1.5B` | `clone=true`、`streaming=true` | 长形式高质量合成，`.wav + .txt` 运行时声音克隆。 |

### 端点（两个变体共有）

- `GET  /healthz` — 引擎状态、能力矩阵、并发快照
- `GET  /v1/audio/voices` — 列出音色
- `GET  /v1/audio/voices/preview?id=...` — 参考音频（仅 file:// 音色有效）
- `GET  /v1/audio/languages` — 引擎覆盖的语言
- `POST /v1/audio/speech` — OpenAI 兼容合成
- `POST /v1/audio/realtime` — 分块流式合成
- `POST /v1/audio/clone` — 一次性上传克隆（`realtime` 下 501；`tts` 可用）

支持 `mp3`、`opus`、`aac`、`flac`、`wav`、`pcm` 六种输出格式（服务端编码单声道
float32，固定 **24 kHz**）。

## 快速开始

### Realtime 变体（默认，低延迟内置音色）

```bash
mkdir -p cache

docker run --rm --gpus all -p 8000:8000 \
  -v "$PWD/cache:/root/.cache" \
  ghcr.io/openttsgroup/vibevoice-open-tts:latest
```

首次启动会下载 `microsoft/VibeVoice-Realtime-0.5B`（约 1.5 GB）。

```bash
curl -s localhost:8000/healthz | jq
curl -X POST localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"你好，来自 VibeVoice。","voice":"en-Wayne_man","response_format":"mp3"}' \
  -o out.mp3
```

### TTS 变体（声音克隆）

```bash
mkdir -p voices cache
# 准备 5-15 秒参考音频和对应转录：
cp ~/my-ref.wav voices/alice.wav
echo "这是参考音频对应的转录文本。" > voices/alice.txt

docker run --rm --gpus all -p 8000:8000 \
  -v "$PWD/voices:/voices:ro" \
  -v "$PWD/cache:/root/.cache" \
  -e VIBEVOICE_VARIANT=tts \
  ghcr.io/openttsgroup/vibevoice-open-tts:latest
```

首次启动下载 `microsoft/VibeVoice-1.5B`（约 4 GB；fp16 需要 ~8-12 GB VRAM）。
然后：

```bash
curl -X POST localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"用我自己的声音问候。","voice":"file://alice","response_format":"mp3"}' \
  -o out.mp3

# 或直接上传音频：
curl -X POST localhost:8000/v1/audio/clone \
  -F 'audio=@my-ref.wav' \
  -F 'prompt_text=这是参考音频对应的转录文本。' \
  -F 'input=用我自己的声音问候。' \
  -o out.mp3
```

## 能力矩阵

| capability | `realtime` | `tts` | 说明 |
|---|---|---|---|
| `clone` | `false` | `true` | TTS 变体可在请求时从任意 `.wav` 提取 speaker embedding；Realtime 只支持预计算 `.pt` 预设。 |
| `streaming` | `true` | `true` | `POST /v1/audio/realtime` 输出 mp3/pcm/opus/aac。 |
| `design` | `false` | `false` | VibeVoice 没有基于文字描述的声音生成接口。 |
| `languages` | `true` | `true` | Realtime 列出预设覆盖的语言；TTS 报告 `en` / `zh`。 |
| `builtin_voices` | `true` | `false` | Realtime 内置 25 个 `.pt`；TTS 无预设，需自备 `file://` 音色。 |

## Realtime 内置音色

`realtime` 镜像打包了 VibeVoice-Realtime 的 25 个预设：

- 英文（生产级）：`en-Carter_man`、`en-Davis_man`、`en-Emma_woman`、`en-Frank_man`、`en-Grace_woman`、`en-Mike_man`、`en-Wayne_man`（默认）
- 多语言实验：`de-Spk0_man`、`de-Spk1_woman`、`fr-Spk0_man`、`fr-Spk1_woman`、`in-Samuel_man`、`it-Spk0_woman`、`it-Spk1_man`、`jp-Spk0_man`、`jp-Spk1_woman`、`kr-Spk0_woman`、`kr-Spk1_man`、`nl-Spk0_man`、`nl-Spk1_woman`、`pl-Spk0_man`、`pl-Spk1_woman`、`pt-Spk0_woman`、`pt-Spk1_man`、`sp-Spk0_woman`、`sp-Spk1_man`

## TTS 音色目录

`tts` 变体下，将 `.wav` + `.txt` 对放入 `${VOICES_DIR}`（默认 `/voices`）。
遵循 Open TTS 规范：每个音色 5-15 秒单声道 `.wav` + 同名 `.txt` 转录；可选
`.yml` 提供元数据。音色通过 `file://<stem>` 在 `GET /v1/audio/voices` 中暴露。

## 环境变量

### 引擎（带 `VIBEVOICE_` 前缀）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VIBEVOICE_VARIANT` | `realtime` | `realtime` 或 `tts`，选择引擎风味 |
| `VIBEVOICE_MODEL` | *(自动)* | HuggingFace repo id 或本地路径。自动默认 `microsoft/VibeVoice-Realtime-0.5B`（realtime）或 `microsoft/VibeVoice-1.5B`（tts）。 |
| `VIBEVOICE_DEVICE` | `auto` | `auto` / `cuda` / `cpu` / `mps` |
| `VIBEVOICE_CUDA_INDEX` | `0` | 多卡指定 GPU 序号 |
| `VIBEVOICE_DTYPE` | `bfloat16` | `bfloat16` / `float16` / `float32`；CPU / MPS 自动回退 `float32` |
| `VIBEVOICE_ATTN_IMPL` | `auto` | `auto` / `flash_attention_2` / `sdpa` / `eager`；flash-attn 不可用自动回退 `sdpa` |
| `VIBEVOICE_INFERENCE_STEPS` | `5` | DDPM 步数。Realtime demo 用 5，1.5B demo 用 10 |
| `VIBEVOICE_CFG_SCALE` | `1.3` | 默认分类器自由引导强度 |
| `VIBEVOICE_DEFAULT_VOICE` | `en-Wayne_man` | Realtime 缺省音色（仅提示） |
| `VIBEVOICE_VOICES_DIR` | *(未设置)* | 覆盖 Realtime 的 `.pt` 预设目录 |
| `VIBEVOICE_REFRESH_NEGATIVE` | `true` | 透传到 `model.generate(refresh_negative=...)`，仅流式生效 |

### 服务级（无前缀）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` | `0.0.0.0` | |
| `PORT` | `8000` | |
| `LOG_LEVEL` | `info` | uvicorn 日志级别 |
| `VOICES_DIR` | `/voices` | `file://` 音色扫描根（`tts` 变体使用） |
| `MAX_INPUT_CHARS` | `8000` | 超出返回 413 |
| `DEFAULT_RESPONSE_FORMAT` | `mp3` | |
| `MAX_CONCURRENCY` | `1` | 同时推理上限 |
| `MAX_QUEUE_SIZE` | `0` | 0 = 不限 |
| `QUEUE_TIMEOUT` | `0` | 秒；0 = 不限 |
| `MAX_AUDIO_BYTES` | `20971520` | `/v1/audio/clone` 上传大小限制（tts 变体） |
| `CORS_ENABLED` | `false` | 设为 `true` 时挂载 `CORSMiddleware`，对**所有端点**放开任意 origin / method / header（不带凭证，详见[规范 §3.7](https://github.com/OpenTTSGroup/open-tts-spec/blob/main/http-api-spec.md#37-cors)）。 |

## Compose

参考 [`docker/docker-compose.example.yml`](docker/docker-compose.example.yml)。

## 请求参数

GET 端点（`/healthz`、`/v1/audio/voices`、`/v1/audio/voices/preview`、
`/v1/audio/languages`）无请求体，最多一个 `id` 查询参数；响应结构参见
[Open TTS 规范](https://github.com/OpenTTSGroup/open-tts-spec/blob/main/http-api-spec.md)。

下列表格描述有请求体的 POST 端点。**状态**列使用固定词汇：

- **required** — 必填，缺失返回 422。
- **supported** — 可选字段，引擎实际消费。
- **ignored** — 为 OpenAI 兼容接受，但永远不生效。
- **conditional** — 行为取决于变体或其他字段，详见"说明"列。
- **extension** — VibeVoice 特有扩展，规范未定义。

### `POST /v1/audio/speech`（application/json）

| 字段 | 类型 | 默认值 | 状态 | 说明 |
|---|---|---|---|---|
| `model` | string | `null` | ignored | 仅用于 OpenAI 兼容；任意值被接受后丢弃。 |
| `input` | string | — | required | 长度 1..`MAX_INPUT_CHARS`；空串 ⇒ 422，超长 ⇒ 413。 |
| `voice` | string | — | required | `realtime` 下必须是内置预设 id；`tts` 下必须是 `file://<id>`（指向 `${VOICES_DIR}/<id>.wav` + `.txt`）。跨变体使用 422。 |
| `response_format` | enum | `mp3` | supported | `mp3`/`opus`/`aac`/`flac`/`wav`/`pcm` 六选一；全局默认由 `DEFAULT_RESPONSE_FORMAT` 覆盖。 |
| `speed` | float | `1.0` | ignored | 范围 `[0.25, 4.0]` 仅做兼容校验；VibeVoice 无变速能力，始终按 `1.0x` 生成。 |
| `instructions` | string \| null | `null` | ignored | 仅用于 OpenAI 兼容；VibeVoice 没有风格指令接口。 |
| `cfg_scale` | float \| null | `null` | extension | 覆盖 `VIBEVOICE_CFG_SCALE`；范围 `[0.1, 10.0]`。 |

### `POST /v1/audio/clone`（multipart/form-data） — 仅 `tts` 变体

`realtime` 变体下返回 `501 Not Implemented`。

| 字段 | 类型 | 默认值 | 状态 | 说明 |
|---|---|---|---|---|
| `audio` | file | — | required | 扩展名须属于 `.wav/.mp3/.flac/.ogg/.opus/.m4a/.aac/.webm`；超过 `MAX_AUDIO_BYTES` ⇒ 413；仅在内存中处理，不落盘到 `${VOICES_DIR}`。 |
| `prompt_text` | string | — | required | 参考音频的转录文本；空串 ⇒ 422。 |
| `input` | string | — | required | 同 `/speech.input`。 |
| `response_format` | string | `mp3` | supported | 同 `/speech`。 |
| `speed` | float | `1.0` | ignored | 同 `/speech`。 |
| `instructions` | string \| null | `null` | ignored | 同 `/speech`。 |
| `cfg_scale` | float \| null | `null` | extension | 同 `/speech`。 |
| `model` | string | `null` | ignored | 仅用于 OpenAI 兼容。 |

### `POST /v1/audio/realtime`（application/json）

请求体与 `/v1/audio/speech` 相同。差异：

| 字段 | 状态覆盖 | 说明 |
|---|---|---|
| `response_format` | 受限 | 仅 `mp3` / `pcm` / `opus` / `aac`；`flac` / `wav` 在流开始前返回 422。 |

## 已知限制

- **Realtime 变体不支持克隆**：为把首包延迟压到 300 ms 以下移除了语义分词器，
  speaker 嵌入只能通过预计算的 `.pt` 预设加载。需要运行时克隆请切换
  `VIBEVOICE_VARIANT=tts`。
- **TTS 变体更重**：VibeVoice-1.5B fp16 需要约 8-12 GB VRAM，延迟比 Realtime
  更高。适合以质量优先的场景。
- **Vendored 推理代码**：TTS 变体加载的 `modeling_vibevoice_inference.py`
  是微软在 2025 年 9 月从上游 repo 移除后的最后一个公开版本副本。文件放在
  [`app/vendored/`](app/vendored/modeling_vibevoice_inference.py) —— 不放在
  submodule 里，这样上游源的 git 历史保持干净，文件属于本仓库自己的 git
  历史。HF 权重（`microsoft/VibeVoice-1.5B`）在本文档发布时仍可访问。
- **英文为主**：两个变体都以英文为主。Realtime 多语言预设
  （`de/fr/it/jp/kr/nl/pl/pt/sp`）为实验性质；TTS-1.5B 主要支持英文和中文。
- **`speed` / `instructions` / `flac`-`wav` 流式**：均忽略并记 warning，见
  参数表。
- **flash-attn** 为构建期最佳努力安装。若 wheel 与宿主 torch / CUDA 不兼容，
  运行时会自动回退到 SDPA。可显式设置 `VIBEVOICE_ATTN_IMPL=sdpa` 跳过探测。
- **模型权重**：首次启动下载约 1.5 GB（realtime）或 4 GB（tts）；挂载
  `/root/.cache` 避免容器重启后重复下载。
