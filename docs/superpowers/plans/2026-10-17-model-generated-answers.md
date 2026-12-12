# Model-generated Answers Implementation Plan

**Goal:** Let the model compose application answers from retrieved and verified video evidence, without prescribed answer sentences.

**Architecture:** Add an answer-generation port to the existing authoritative workflow. The application always binds a model adapter; the controller still owns evidence receipts, citations, cancellation and replay. Preserve the deterministic renderer only for callers that explicitly omit the model port, not as a fallback when application generation fails.

**Constraints:** Preserve existing uncommitted changes and historical answers. No migrations, new dependencies, reindexing or video uploads. Do not grant generated text authority to invent evidence IDs, timestamps or verification status. Ordinary evidence insufficiency also gets a model-authored explanation; operational errors retain system messages.

## Implementation

- [x] Add integration tests in `tests/app/test_answer_generation.py` using the real application workflow and storage with a model protocol fixture. Assert verbatim model text, grounded temporal context, model-authored insufficiency, invalid references, cancellation, failure and immutable replay.
- [x] Add `app/answer_generation.py`: construct a bounded evidence context, distinguish verified facts from retrieval captions, call the existing agent chat endpoint, validate text/references and persist the prompt. No answer examples or output sentence templates.
- [x] Extend `query/workflow.py` with an optional callable `answer_generator`. Guard its call before and after with cancellation/deadline/model-turn checks, persist its request/output, and pass generated text into the existing envelope issuance. Generate an explanation on semantic failures but never start model work after an operational failure.
- [x] Extend `query/causal/answer_renderer.py` and `phase_controller.py` to accept generated text without rewriting it. Carry the actual verified temporal description instead of a generic frame description. Bind the adapter in `app/query_service.py` and remove the target-specific prompt example from `app/query_providers.py`.
- [x] Update model protocol fixtures to implement the new generation call and assert evidence semantics instead of legacy canned sentences. Run focused application/query tests, then the full Python suite and frontend contracts because the shared workflow is affected.
- [x] Restart the existing local service after checking for active jobs. Submit a fresh first-occurrence question for the existing video, inspect generated text and stored model context, and verify history replay without additional model calls.

Independent review also led to regression tests for verified description corrections, model-selected citations, foreign-source context claims, and sparse unselected packet rows. Context rows now pass the existing claim source/time/subject validation before entering generation. See `reports/model-generated-answers-2026-10-17.md` for verification evidence.

## Verification

Run `.venv/Scripts/python.exe -m pytest tests/app/test_answer_generation.py -q` before implementation and observe failures because the model is not called to write answers. After implementation run `.venv/Scripts/python.exe -m pytest tests/app tests/causal tests/runtime tests/integration -q`, then `.venv/Scripts/python.exe -m pytest -q` and `node --test tests/frontend/*.test.mjs`. Record live evidence and any service limitation in a short report. No commit or branch changes are required for this user request.
