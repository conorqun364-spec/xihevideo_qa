# XiheVideo model tools migration verification

Date: 2026-10-17

The model tool adapters from `E:\code\my_code\XiheVideo` were copied into the standalone `xihevideo_causal_qa` package. The source repository was not modified and no `agent` package import remains in the migrated runtime.

## Imported runtimes

- Remote vision, OCR, VLM and ASR adapters use explicit application settings and the existing HTTP/WebSocket model services.
- Slow R50 AVA uses the copied local bundle `modelstore/slow-r50-ava-v2.2`.
- Local Chinese Vosk uses `modelstore/vosk-model-small-cn-0.22`.
- Audio energy detection and audio/visual overlap are local deterministic fallbacks. They do not claim semantic sound classes or causality.

The copied AVA files were SHA-256 verified against the source bundle:

| File | SHA-256 |
| --- | --- |
| `slow_r50_ava_v2_2.pyth` | `30520afe4526463684daedfd3a92c9ddf4ed477d67cccd614abe3770d8c270a3` |
| `ssdlite320_person.pth` | `a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2` |
| `ava_action_list.pbtxt` | `6759290ef3cb5b0339291f2e9dc8994ce74277123f75911fc30d53e30baa5e28` |

The Vosk bundle was also copied and verified by `scripts/import-model-bundles.ps1`.

## Verification

- `tests/model_tools`: 125 passed, 2 warnings.
- Full Python regression after the final lineage, lifecycle and validation fixes: 2210 passed, 35 skipped. Skips require separately configured PostgreSQL/Milvus/S3 services or Windows symlink privilege.
- Frontend contract tests: 41 passed.
- Real registered video `3f8c54e8ff574a5c8beb5e3a75838a6d` was used for live calls. Object detection, vehicle features, sensitive-content classification, face detection, traffic accident inspection, tracking, VLM, remote ASR, local Vosk ASR, keyword matching, audio-energy detection and audio/visual fusion completed and replayed immutable result artifacts in the broad run. OCR and plate recognition initially exposed a gateway envelope compatibility issue; after fixing that parser, dedicated reruns completed and are recorded separately. The video has no useful person-action target, so AVA verification covered model loading and bounded inference rather than action accuracy.

The live results are stored in `reports/model-tools-live-2026-10-17.json`, `reports/model-tools-ocr-live-2026-10-17.json`, and `reports/model-tools-plate-live-2026-10-17.json`. These artifacts contain sanitized model outputs and no credentials or local paths.

Each invocation is limited to a registered ready video, its active revision and source checksum, a maximum 12-second interval, and stored evidence frames. Results are immutable runtime observations with source references; they are not silently promoted into the causal QA evidence authority.
