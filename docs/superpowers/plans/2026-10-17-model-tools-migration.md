# XiheVideo Model Tools Migration

**Goal:** Migrate the existing XiheVideo model capabilities into this standalone project with a usable registry, scoped video invocation API and independent provider modules.

**Architecture:** Keep migrated provider algorithms in `model_tools/providers`; adapt their configuration explicitly from the application's Settings. A model-tool service owns the tool catalog, trusted source media inputs, bounded execution and immutable result artifacts. Existing causal tools and answer generation remain the authority for verified QA; detector output is an observation, never an automatic causal fact.

**Constraints:** The source repository is read-only. Preserve current uncommitted application changes. Do not copy secrets or import `agent` from the old project. Copy installed model bundles into this project's modelstore after validating destination paths; retain source data. Heavy optional local dependencies must not be required for the web application to start. Missing models and provider failures must be reported explicitly, never as successful empty detections.

## Tasks

- [x] Migrate and test remote vision/OCR/VLM/ASR and local audio adapters from `agent/providers/model_providers.py`; remove implicit external environment loading and cross-project configuration lookup.
- [x] Migrate and test the current Slow R50 AVA inference provider, artifact verification and runtime diagnostics; keep torch/OpenCV imports lazy. Copy the required local bundles and record checksums.
- [x] Implement a typed catalog and tool service for object detection/tracking, vehicle features, OCR, plates, sensitive content, faces, traffic accidents, action recognition, VLM clips, transcription, keywords and sound energy. Inputs use registered video/evidence IDs and source-time intervals rather than arbitrary client filesystem paths.
- [x] Add explicit settings, optional dependencies, authenticated catalog/invocation/artifact-read APIs, endpoint purpose comments and application lifecycle composition. Store output as an immutable scoped runtime observation with source refs and expose sanitized JSON to API clients.
- [x] Write failing service/API tests first; run migrated provider protocol tests and relevant full application/causal regressions. Independently review migration, source/time attribution, error reporting and optional dependency behavior.
- [x] Reuse existing model service configuration, run actual representative tool calls, restart the idle local app and verify catalog/API availability. Document models that require optional dependency installation or remote services unavailable in this environment.

## Validation

Provider tests use protocol fakes only at remote SDK boundaries and exercise original algorithms. Service tests cover source/video isolation, timeline preservation, immutable artifacts, unavailable runtimes, path injection, invalid model payloads and closing resources. Live checks use registered source videos and explicitly report inference success separately from mere configuration or artifact presence.
