from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.artifacts import Observation, store_observation_with_lease
from xihevideo_causal_qa.runtime.errors import ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor
from xihevideo_causal_qa.runtime.transcript import TranscriptStore

from tests.media.test_revision_scope_contract import make_scope
from tests.runtime.test_ledger_lifecycle import create_persisted_run, make_repository
from tests.runtime.test_replay_projection import MemoryArtifactStore
from tests.runtime.test_tool_attempt_lifecycle import make_tool_call, terminal_for


NOW = datetime(2026, 9, 8, 10, 0, tzinfo=timezone.utc)


def make_completed_run():
    repository = make_repository()
    run = create_persisted_run(repository, "replay-determinism")
    repository.start_run(run.run_id)
    pending = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id="tool-call-replay")
    )
    running = repository.start_attempt(
        pending.attempt_id,
        provider_call_id="provider-replay",
    )
    completed = repository.finish_attempt(
        running.attempt_id,
        terminal_for(ExecutionStatus.SUCCEEDED, provider_call_id="provider-replay"),
    )
    store = MemoryArtifactStore()
    observation = Observation.create(
        observation_id="observation-replay",
        run_id=run.run_id,
        trace_id=run.trace_id,
        scope=make_scope(),
        phase=CausalPhase.ANCHOR_CONFIRM,
        phase_id=completed.phase_id,
        tool_call_id=completed.tool_call_id,
        attempt_id=completed.attempt_id,
        payload={"items": [{"id": "candidate-1", "reason": "braking"}]},
        source_refs=("source:video-1",),
        provenance=("runtime:test-replay",),
        coverage_gaps=(),
        created_at=NOW + timedelta(seconds=3),
    )
    stored = store_observation_with_lease(observation, store)
    repository.append_observation_artifact(stored)
    transcript = TranscriptStore(repository, run_id=run.run_id, trace_id=run.trace_id)
    transcript.append_decision(
        run.trace_id,
        {
            "entry_kind": "answer",
            "phase": observation.phase,
            "phase_id": observation.phase_id,
            "tool_call_id": observation.tool_call_id,
            "attempt_id": observation.attempt_id,
            "artifact_id": stored.artifact_ref.artifact_id,
            "content_digest": stored.artifact_ref.content_digest,
            "provenance": ("controller:answer",),
            "payload": {
                "answer_envelope": {
                    "answer": "vehicle stopped because braking was observed",
                    "evidence_refs": [stored.artifact_ref.artifact_id],
                }
            },
            "created_at": NOW + timedelta(seconds=4),
        },
    )
    repository.finish_run(
        run.run_id,
        ExecutionStatus.SUCCEEDED,
        output_digest="sha256:answer-output",
    )
    return repository, run, store, stored.artifact_ref


class ProviderMustNotRun:
    def __init__(self) -> None:
        self.calls = 0

    def call(self, *_args: object, **_kwargs: object) -> object:
        self.calls += 1
        raise AssertionError("read-only replay must not call a provider")


def test_replay_is_read_only_deterministic_and_reconstructs_answer_envelope() -> None:
    repository, run, store, _ = make_completed_run()
    provider = ProviderMustNotRun()
    supervisor = RuntimeSupervisor(
        repository,
        artifact_store=store,
        provider=provider,
    )

    first = supervisor.replay_run(run.run_id)
    second = supervisor.replay_run(run.run_id)

    assert first.complete
    assert first.status is ExecutionStatus.SUCCEEDED
    assert first.answer_envelope["answer"].startswith("vehicle stopped")
    assert first.ledger_digest == second.ledger_digest
    assert first.trace_digest == second.trace_digest
    assert first.answer_envelope == second.answer_envelope
    assert provider.calls == 0


def test_replay_missing_artifact_is_incomplete_without_fabricating_answer() -> None:
    repository, run, store, artifact_ref = make_completed_run()
    del store.payloads[artifact_ref.artifact_id]

    result = RuntimeSupervisor(repository, artifact_store=store).replay_run(run.run_id)

    assert not result.complete
    assert result.error_code is ErrorCode.REPLAY_INCOMPLETE
    assert result.status is ExecutionStatus.UNRESOLVED
    assert result.answer_envelope == {}
    assert artifact_ref.artifact_id in result.missing_artifact_ids


def test_reexecute_creates_new_run_lineage_and_leaves_old_run_unchanged() -> None:
    repository, run, store, _ = make_completed_run()
    supervisor = RuntimeSupervisor(repository, artifact_store=store)

    reexecuted = supervisor.reexecute_run(
        run.run_id,
        overrides={"reason": "manual_reexecute", "model_version": "2"},
    )

    assert reexecuted.run_id != run.run_id
    assert reexecuted.reexecutes_run_id == run.run_id
    assert reexecuted.parent_run_id == run.run_id
    assert reexecuted.status is ExecutionStatus.PENDING
    assert repository.get_run(run.run_id).status is ExecutionStatus.SUCCEEDED
    entries = repository.list_transcript_entries(run_id=reexecuted.run_id)
    assert entries[0].entry_kind == "reexecute"
    assert entries[0].payload["reason"] == "manual_reexecute"

