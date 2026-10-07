from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.rollout.repository import RolloutRepository
from xihevideo_causal_qa.rollout.shadow_runner import ShadowRunner
from xihevideo_causal_qa.runtime.query_engine import QueryEngine
from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore
from tests.causal.test_react_workflow import setup, execute
from tests.runtime.test_ledger_lifecycle import make_repository
from tests.runtime.test_replay_projection import MemoryArtifactStore


def test_shadow_executes_full_query_in_isolated_runtime_and_replays_without_providers():
    production = make_repository()
    objects = InMemoryObjectStore()
    objects.put("production/existing", b"unchanged")
    runner = ShadowRunner(RolloutRepository(production.connection), objects)
    calls = []

    def execute_shadow(workspace):
        fixture = setup()
        previous = fixture.repo
        fixture.repo = make_repository(workspace.connection)
        identity = fixture.repo.reserve_run_identity("phase2-request")
        assert identity.run_id == fixture.run.run_id
        fixture.run = fixture.repo.create_run(fixture.context.snapshot, fixture.engine.definition,
                                              identity, trace_id=fixture.run.trace_id)
        previous.connection.close()

        class ShadowArtifactStore(MemoryArtifactStore):
            def put(self, payload, reference):
                workspace.objects.put(reference.storage_key, payload)
                return reference

            def read(self, reference):
                return workspace.objects.read(reference.storage_key)

        fixture.engine = QueryEngine(fixture.repo, fixture.invoker, artifact_store=ShadowArtifactStore(),
                                      controller=fixture.engine.controller, definition=fixture.engine.definition,
                                      max_retries=0)
        answer = execute(fixture)
        calls.extend(fixture.invoker.calls)
        assert answer.occurrences and answer.citations
        replay = RuntimeSupervisor(fixture.repo,
            artifact_store=fixture.engine.tool_executor.artifact_store).replay_run(fixture.run.run_id)
        assert replay.complete
        return {"answer_envelope": answer, "calls": calls, "replay_complete": replay.complete,
                "query_snapshot_digest": fixture.context.snapshot.digest()}

    scope = setup().context.scope
    trace = runner.run_shadow_query(scope, "shadow-full-react", sha256_digest("fixture"), execute_shadow)
    assert trace.status == "succeeded"
    assert calls[0] == "locate_video_candidates"
    assert "verify_video_candidate" in calls and "retrieve_causal_evidence" in calls
    payload = runner.replay(scope, "shadow-full-react")
    assert payload["answer_envelope"]["answer_status"] == "answered_with_limitations"
    before = tuple(calls)
    assert runner.run_shadow_query(scope, "shadow-full-react", sha256_digest("fixture"),
                                   lambda _: (_ for _ in ()).throw(AssertionError("must replay"))) == trace
    assert tuple(calls) == before
    assert production.connection.execute("SELECT count(*) FROM agent_runs").fetchone()[0] == 0
    assert production.connection.execute("SELECT count(*) FROM causal_query_records").fetchone()[0] == 0
    assert objects.read("production/existing") == b"unchanged"
    assert trace.artifact_key.startswith("shadow/")
