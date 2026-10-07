from dataclasses import replace

import pytest

from tests.retrieval.test_query_seed_contract import RecordingPort, make_snapshot, make_policy
from xihevideo_causal_qa.retrieval.fusion import cluster_and_fuse_occurrences, FusionProfile
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def hit(*,branch='query:original:frame_visual',span=(1000,2000),family='source1',rank=1):
    value = RecordingPort().search_query(make_snapshot(),make_policy())[0].assign_branch(branch)
    return replace(value,span=GlobalTimeSpan(*span),rank=rank,provenance=(f'root_family:{family}',))


def test_overlapping_same_root_modalities_vote_once_and_seeds_take_max():
    hits = (hit(),hit(branch='query:original:asr'),hit(branch='seed:s1:frame_visual'),hit(branch='seed:s2:frame_visual',rank=2))
    candidates, _ = cluster_and_fuse_occurrences(make_snapshot(),hits,(),make_policy())
    assert len(candidates) == 1
    assert candidates[0].query_fusion_score == pytest.approx(1/61)
    assert candidates[0].seed_rank_vote == pytest.approx(1/61)
    assert len(candidates[0].query_ranks) == len(candidates[0].seed_ranks) == 2


def test_temporal_clustering_does_not_bridge_nonoverlapping_occurrences():
    hits = (hit(span=(1000,2000)),hit(span=(1800,3000)),hit(span=(2800,4000)))
    candidates, _ = cluster_and_fuse_occurrences(make_snapshot(),hits,(),make_policy())
    assert len(candidates) == 2
    assert not any(c.span == GlobalTimeSpan(1000,4000) for c in candidates)


def test_weighted_family_vote_uses_profile_weights_without_double_count():
    profile = FusionProfile(channel_weights=(('frame_visual',2.0),('asr',0.5)))
    visual = hit()
    audio = replace(hit(branch='query:original:asr'),channel='asr')
    candidates,_ = cluster_and_fuse_occurrences(make_snapshot(),(visual,audio),(),make_policy(),profile)
    assert candidates[0].query_fusion_score == pytest.approx(2/61)


def test_seed_weight_cap_is_only_rank_vote_not_confirmation():
    candidates,_ = cluster_and_fuse_occurrences(make_snapshot(),(hit(branch='seed:s1:frame_visual'),),(),replace(make_policy(),seed_total_weight_cap=0.001))
    assert candidates[0].seed_rank_vote == 0.001
    assert candidates[0].query_fusion_score == 0
    assert not hasattr(candidates[0],'confirmed')
