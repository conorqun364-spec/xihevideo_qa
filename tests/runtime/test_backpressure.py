from datetime import timedelta

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError
from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit


def test_queue_full_rejects_entire_batch_and_recovers_after_drain():
    repo = repository(queue_capacity=1)
    submit(repo, item())
    with pytest.raises(ContractError, match="queue_full"):
        submit(repo, item(batch="other", shard="second"))
    claim = repo.claim_next("worker", now=NOW)
    repo.complete(claim, api("checkpoint").StageResult(output_digest="done"), now=NOW)
    submit(repo, item(batch="other", shard="second"))
    assert repo.queue_depth() == 1


@pytest.mark.parametrize("metrics,reason", [({"disk_watermark": .95}, "disk_high_watermark"),
    ({"provider_inflight": 3}, "provider_rate_limit"), ({"gpu_available": 0}, "gpu_unavailable"),
    ({"low_priority": 1, "queue_depth": 8}, "low_priority_paused")])
def test_external_pressure_defers_and_recovers(metrics, reason):
    module = api("backpressure")
    limits = dict(disk_high_watermark=.9, provider_capacity=3, low_priority_watermark=8)
    decision = module.apply_backpressure(metrics, limits)
    assert decision.kind is module.QueueDecisionKind.DEFER
    assert decision.reason == reason
    assert module.apply_backpressure({}, limits).kind is module.QueueDecisionKind.ADMIT


def test_admission_hook_runs_outside_sqlite_transaction():
    repo = repository()
    submit(repo, item())
    def admission(work):
        assert not repo.connection.in_transaction
        return True
    assert repo.claim_next("worker", now=NOW, admission=admission) is not None
