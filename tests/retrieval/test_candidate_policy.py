from dataclasses import replace

from tests.retrieval.test_query_seed_contract import RecordingPort, make_snapshot, make_policy
from xihevideo_causal_qa.retrieval.candidate_policy import expand_probe_if_needed


def test_probe_expands_when_returned_boundary_is_still_qualified():
    hit = RecordingPort().search_query(make_snapshot(), make_policy())[0].assign_branch('query:original:frame_visual')
    hits = (hit, replace(hit, candidate_id='second', rank=2))
    decision = expand_probe_if_needed(hits, make_policy(), current_limit=2)
    assert decision.expand
    assert decision.limit == 4


def test_short_probe_does_not_claim_truncation():
    hit = RecordingPort().search_query(make_snapshot(), make_policy())[0].assign_branch('query:original:frame_visual')
    assert not expand_probe_if_needed((hit,), make_policy(), current_limit=2).expand
