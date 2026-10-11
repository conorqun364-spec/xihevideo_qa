# Application Provider Verification

Date: 2026-10-11 (Asia/Shanghai)

Workspace: `E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c`

Branch: `codex/complete-application`

This report records actual local media and remote provider checks. Credentials,
authorization headers, service hostnames, and raw provider error bodies are omitted.
No reference configuration files were modified. These checks do not constitute
production rollout approval or verification of the entire application workflow.

## Live Results

| Operation | Configured model | Observed result |
| --- | --- | --- |
| Agent chat | `deepseek-flash` | Passed; nonempty two-character response; thinking disabled; 672 ms. |
| Text embeddings | `Qwen3-Embedding-0.6B` | Passed; two inputs returned two vectors, each with 1,024 dimensions; 93 ms. |
| Image understanding | `Qwen3.6-27B-FP8` | Passed; correctly identified red in a real FFmpeg-generated 96 x 64 image extracted at source timestamp 0 ms; 1,625 ms. |
| Speech transcription, final implementation | `asr-wss` over WebSocket | Passed; 51 transcript characters from 4.53 seconds of locally synthesized English speech; recognized both "door" and "room"; 875 ms. |

Durations are individual observed request times, not latency guarantees. The final
ASR run used `websockets 16.1.1` in the worktree virtual environment. The earlier
chat, embedding, and image checks were separate live calls, not one combined E2E
application run.

The ASR response supplied text without segment timestamps. The adapter returns
`{"text": ...}` without inventing segments. Ingestion can therefore represent the
transcript with coarse timing.

## ASR Protocol Finding

- `POST /v1/audio/transcriptions` returned HTTP 501 for both `json` and
  `verbose_json`, with a real audible English sample. The safe diagnostic was
  that `speech-to-text` does not support the `openai-chat/audio` operation.
- `POST /api/v1/asr/transcribe` returned HTTP 404.
- The working route is WebSocket `/v1/ws?lang=en&use_speaker=false`, selecting
  protocol model `asr-wss`. The client verifies the `action=started`, `code=0`
  message, sends 16 kHz mono signed 16-bit little-endian PCM, sends the binary
  terminator `{"end": true}`, and reads until the terminal `end=true` message.
- The final adapter uses `websockets.sync.client.connect`, with `proxy=None`,
  configured TLS verification, bounded open/close timeouts, receive deadlines,
  and a 1 MiB maximum response message. It contains no handwritten WebSocket
  framing or HTTP upgrade parser.
- PCM conversion uses the bounded media subprocess runner and a temporary file,
  enforcing the configured duration limit and a 64 MiB output limit.
- Protocol selection is explicit. The default remains `openai`; an HTTP failure
  never silently selects WebSocket or a local model. HTTP 501 is non-retryable.

## Health Evidence

The final live ASR client reported the following safe states:

```json
{
  "before_inference": {
    "service": "asr",
    "status": "unchecked",
    "check": "websocket_handshake",
    "catalog_status": "unchecked",
    "handshake_status": "available",
    "inference_status": "unchecked"
  },
  "after_inference": {
    "service": "asr",
    "status": "available",
    "check": "websocket_handshake",
    "catalog_status": "unchecked",
    "handshake_status": "available",
    "inference_status": "available"
  }
}
```

Catalog membership and a successful WebSocket handshake do not establish that
inference works. Health records the most recent inference result on the same
`ModelClient` instance; creating a new instance resets that inference state to
`unchecked`. Health checks send no audio.

## Generated Audio

The sample was generated locally with Windows `System.Speech`, using
`Microsoft Zira Desktop` and this input sentence:

> The red door is open. A person walks into the room.

- Original speech WAV (199,990 bytes):
  `C:/Users/hl/AppData/Local/Temp/xihe-asr-65f8da3e448748c69423b51dc571bdf0/english.wav`
- FFmpeg-converted mono 16 kHz PCM WAV (145,164 bytes, approximately 4.53 seconds):
  `C:/Users/hl/AppData/Local/Temp/xihe-asr-65f8da3e448748c69423b51dc571bdf0/english-16khz.wav`

Both files were confirmed present when this report was written. These are
temporary audio artifacts; the converted WAV is the input used for final live
ASR verification and is suitable for muxing into the E2E test video.

## Exact E2E Overrides

Load the two authorized reference files explicitly at startup. In PowerShell:

```powershell
$env:XIHE_CONFIG_FILES = 'E:/code/my_code/XiheVideo/.env;E:/code/my_code/XiHeRAG/.env'
$env:XIHE_ASR_PROTOCOL = 'websocket'
$env:XIHE_ASR_MODEL = 'asr-wss'
$env:XIHE_ASR_PROTOCOL_MODEL = 'asr-wss'
$env:XIHE_ASR_ENDPOINT_PATH = '/v1/ws'
$env:XIHE_ASR_LANGUAGE = 'en'
$env:XIHE_AGENT_MODEL = 'deepseek-flash'
$env:XIHE_AGENT_ENABLE_THINKING = 'false'
$env:XIHE_VLM_MODEL = 'Qwen3.6-27B-FP8'
$env:XIHE_EMBEDDING_MODEL = 'Qwen3-Embedding-0.6B'
```

`XIHE_ASR_MODEL=asr-wss` aligns persisted ingestion provenance with the actual
protocol model. With no ASR base/key override, the WebSocket adapter derives the
scheme and host from the configured model service and reuses its credentials
only for the same origin. A different service can be configured explicitly with
`XIHE_ASR_BASE_URL` and `XIHE_ASR_API_KEY`. English is selected for this generated
sample; the WebSocket default language is `mandarin` when the setting is empty.

The application does not discover adjacent project configuration implicitly.
`XIHE_CONFIG_FILES` uses `os.pathsep` (semicolon on Windows); repeatable startup
`--config-file` arguments or `Settings.from_env(config_files=[...])` are also
supported. Process environment values override reference files, and `XIHE_`
names override provider aliases within a configuration layer.

## Automated Verification

Final command, with temporary output located on E: because C: was low on space:

```powershell
$xiheVerifyTemp = Join-Path (Get-Location) 'data/verification-temp'
New-Item -ItemType Directory -Force -Path $xiheVerifyTemp | Out-Null
$env:TEMP = $xiheVerifyTemp
$env:TMP = $xiheVerifyTemp
.venv/Scripts/python.exe -m pytest tests/app/test_settings.py tests/app/test_providers.py tests/app/test_media.py tests/app/test_ingestion.py::test_unavailable_optional_asr_keeps_visual_evidence_with_explicit_gap -q
```

Result: **89 passed in 11.68 seconds**.

Coverage includes explicit configuration and secret-safe representations; HTTP
payloads and failures; local WebSocket integration with fragmented responses;
real FFmpeg PCM conversion, frames, and source timestamps; resource bounds;
health discovery versus inference; and the ingestion worker's audited
`asr_unavailable` coverage gap while retaining visual evidence. The ingestion
gap implementation is owned by the ingestion worker, not this adapter task.

The six authorized adapter source/test files passed syntax checks and a scan
against the live reference credential values found zero matches. A source scan
confirmed the temporary raw WebSocket implementation was fully removed.

Runtime dependencies used are HTTPX, python-dotenv, FFmpeg/ffprobe, and
`websockets>=15,<17`; pytest and Pillow are used by the tests. Dependency files
and installations were managed by the coordinator. No commit was made by this
adapter task.

## Additional Settings Delivered

`database_url` is optional and excluded from representation. `object_store`
defaults to `filesystem` and accepts only `filesystem` or `s3`. The S3 endpoint,
bucket, access key ID, secret access key, and session token are excluded from
representation; `s3_region` defaults to `us-east-1`. These fields are covered by
the settings tests; database and object-store wiring belongs to the coordinator.
