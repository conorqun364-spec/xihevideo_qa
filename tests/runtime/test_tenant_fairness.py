from collections import Counter
from datetime import timedelta

from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit


def test_weighted_tenants_and_video_quotas_survive_multiple_instances(tmp_path):
    limits = dict(max_running=1, max_per_video=1, tenant_weights={"a": 2, "b": 1})
    first = repository(tmp_path / "queue.db", **limits)
    second = repository(tmp_path / "queue.db", **limits)
    submit(first, *(item(tenant=tenant, video=f"v{i % 2}", shard=str(i))
                    for tenant in ("a", "b") for i in range(30)))
    order = []
    for index in range(30):
        repo = (first, second)[index % 2]
        claim = repo.claim_next(str(index), now=NOW)
        order.append(claim.item.tenant_id)
        repo.complete(claim, api("checkpoint").StageResult(output_digest="done"), now=NOW)
    assert Counter(order) == {"a": 20, "b": 10}
    assert all("b" in order[i:i + 4] for i in range(27))


def test_video_and_shard_limits_include_other_scheduler_owners(tmp_path):
    repo = repository(tmp_path / "queue.db", max_per_video=1)
    submit(repo, item(video="one", shard="a"), item(video="one", shard="b"), item(video="two", shard="a"))
    first = repo.claim_next("first", now=NOW)
    second = repo.claim_next("second", now=NOW)
    assert first.item.video_id != second.item.video_id
    assert repo.claim_next("third", now=NOW) is None


def test_priority_aging_prevents_starvation():
    repo = repository(max_running=1, starvation_seconds=10)
    low = item(priority=-100, shard="old")
    submit(repo, low)
    high = item(batch="new", priority=100, shard="new")
    repo.submit_batch(api().BatchRequest("new", (high,)), now=NOW + timedelta(seconds=9))
    assert repo.claim_next("worker", now=NOW + timedelta(seconds=11)).item == low
