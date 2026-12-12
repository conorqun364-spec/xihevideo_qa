# Model-generated application answers, 2026-10-17

## Behavior

The application now binds `ModelAnswerGenerator` to the existing query workflow.
The final agent call receives the original question, verified claims and event
observations, source timestamps, scoped evidence descriptions and coverage gaps.
The returned `answer_text` is preserved verbatim. There is no example answer or
target-specific red/green square example in the generation prompt. The earlier
target-specific verification prompt example was also removed.

The controller retains authority over evidence, citations and answer status.
Semantic insufficiency gets a generated explanation; provider errors, invalid
responses, cancellation and deadlines retain technical failure handling rather
than silently falling back to a canned successful answer. Core consumers that
omit the optional generation port retain their existing renderer; application
requests always use the port. Existing historical records are unchanged.

`answer-request`, `answer-context` and `answer-generation` are immutable model
records. The last contains the model's text and evidence references. Diagnostics
include `query.answer_generation` and the existing `model.agent` timer; they
overlap and should not be summed.

## Verification

- Regression tests first reproduced the fixed-text behavior and absence of a
  final generation call. The unverified-target fixture was then adjusted to
  supply valid unresolved observations rather than malformed model references.
- Focused answer/query/refinement tests: 56 passed.
- Independent review reproduced and fixed two context/citation defects: raw
  retrieval descriptions are never promoted to verified claims; all validated
  directional statements and the verified target description reach generation.
  The selected verified references now drive the displayed and replayed citations.
  The new regression tests failed before these fixes. Expanded focused tests:
  110 passed. Runtime model-budget/deadline/failure guards: 3 passed.
- Frontend tests: 41 passed; the existing UI preserves answer prose.
- Full Python regression before the final shared-context validation refinement:
  2080 passed, 35 skipped, one existing FastAPI/Starlette HTTPX deprecation warning.
  Optional live PostgreSQL/Milvus/S3 cases and Windows symlink cases were skipped.
- A second review identified foreign-source and sparse context rows in low-level
  core providers. Two new tests reproduced both defects before the fix. Context
  rows now reuse the existing per-claim source, time, subject and field checks.
  After this final refinement, all causal tests plus affected application
  generation/query/temporal/refinement/outcome tests passed: 572 passed. The
  complete suite was not rerun after this narrowly scoped validation refinement.

## Real model check

A fresh request using the updated query service could not be created because
the running video-analysis transaction held the SQLite write lock. No existing
job was interrupted and no historical answer was overwritten.

The real configured agent endpoint was instead called once through the new
generator using the digest-checked frozen evidence from query
`12f755cf403a4f4390274140d2f7e319`. Six evidence rows and the saved sufficiency
audit were supplied, without the old answer text. The source audit contains
`first_visible_ms=3000` and `prior_frame_ms=2900`; these values were read from
storage, not inserted as an answer constant. The model returned:

> 根据已验证画面，红色方块在约 3.0 秒处首次可见：在 3000 毫秒的帧中它已出现在画面右侧偏中位置，而前一帧为 2900 毫秒。因此可以确认首次出现的边界在 2.9 秒到 3.0 秒之间，精确到两帧之间的具体瞬间无法确定。

Its evidence reference was `evidence-ed7ad4c2d4750346fe454b10`, a member of the
verified reference set. This is a live synthesis check on historical evidence,
not a new extraction/localization run or a new result saved through the API.
Model prose remains probabilistic; reference validation cannot prove every
natural-language sentence semantically correct.

## Fresh HTTP query after restart

The active analysis finished with no remaining active jobs. The application was
restarted on port 8765 with CurveStream preserved. The fresh API request
`e8c45e9358bd411eb522070af674bb2f` ran the complete updated workflow against the
existing source and produced:

> 红色方块第一次可见是在约 3000 毫秒处，位于白色背景画面的右侧。该首次出现边界的精度为粗粒度：前一帧是 2900 毫秒，因此只能确定它出现在这两帧之间，无法精确到具体毫秒。

The response exactly matches the persisted `answer-generation` model record.
Its selected reference `evidence-ea32434fc2b541f3182dce3e` matches the displayed
3000-3100 ms source citation. The generation claim describes the red square on
the right of a white background, as returned by the fresh visual verification;
all original captions remain marked `retrieval_only` in the prompt.

Total request latency was 24.612 seconds; answer generation was 2.516 seconds.
These are one-run measurements, not latency guarantees. A separate service
instance with chat/embed methods forbidden successfully replayed this query,
verified its frozen dependencies and returned the identical model prose without
remote calls. The server remains available at `http://127.0.0.1:8765/`.
