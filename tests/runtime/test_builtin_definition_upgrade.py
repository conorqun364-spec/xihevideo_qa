import json
from pathlib import Path

from tests.runtime.test_ledger_lifecycle import make_repository
from tests.runtime.test_queryengine_runtime_integration import _agent_service_values, _make_runtime_service
from xihevideo_causal_qa.runtime.definitions import AgentDefinition, BUILTIN_AGENT_DEFINITION_VERSION
from xihevideo_causal_qa.runtime.errors import ExecutionStatus
from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor


def test_new_builtin_grant_coexists_with_frozen_pre_batch_definition():
    # Exported unchanged from the pre-optimization definitions.py + AgentService defaults
    # in data/query-optimization-20261108/baseline using this test's scope and budget.
    # Keep the material here so CI does not depend on local benchmark backups.
    frozen = json.loads((Path(__file__).parents[1] / 'fixtures' /
                        'legacy_builtin_agent_definition_1_0_0.json').read_text(encoding='utf-8'))
    legacy = AgentDefinition.from_mapping(frozen)
    assert legacy.version == '1.0.0'
    assert legacy.definition_hash == 'sha256:a844db105dae8875648a6c5d488e16b4de248b1e8b5d22b4f1df025263b00794'
    assert 'verify_video_candidates' not in legacy.tools
    repository = make_repository()
    old_service = _make_runtime_service(repository)
    old_values = _agent_service_values()
    old_run = old_service.start_run(**old_values, definition=legacy, allowed_tools=legacy.tools)
    repository.finish_run(old_run.run_id, ExecutionStatus.FAILED_TERMINAL, reason_code='test:recorded-history')
    old_row = tuple(repository.connection.execute(
        'SELECT * FROM agent_definitions WHERE definition_hash=?', (legacy.definition_hash,)).fetchone())
    replay = RuntimeSupervisor(repository, artifact_store=old_service.artifact_store)
    before = replay.replay_run(old_run.run_id)
    assert before.complete

    service = _make_runtime_service(repository)
    new_values = {**_agent_service_values(), 'request_id': 'query-after-batch-upgrade',
                  'idempotency_key': 'query-after-batch-upgrade'}
    new_run = service.start_run(**new_values)

    assert new_run.definition_version == BUILTIN_AGENT_DEFINITION_VERSION == '1.1.0'
    assert new_run.definition_hash != old_run.definition_hash
    assert 'verify_video_candidates' in service.query_engine(new_run.run_id).definition.tools
    assert service.start_run(**new_values).run_id == new_run.run_id
    assert repository.connection.execute('SELECT COUNT(*) FROM agent_definitions').fetchone()[0] == 2
    assert tuple(repository.connection.execute(
        'SELECT * FROM agent_definitions WHERE definition_hash=?', (legacy.definition_hash,)).fetchone()) == old_row
    historical = replay.replay_run(old_run.run_id)
    assert historical.complete and historical.trace_digest == before.trace_digest
    assert historical.ledger_digest == before.ledger_digest
    assert repository.get_run(old_run.run_id).definition_version == '1.0.0'
