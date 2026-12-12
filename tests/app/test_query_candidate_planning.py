"""Source-bound candidate planning never turns recall into verified claims."""
from dataclasses import replace
import importlib
import importlib.util
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.query.causal.candidate_ranking import QualifiedCandidateSet
from xihevideo_causal_qa.retrieval.contracts import CandidateSpan
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, ScopeContext


def planner():
    module = 'xihevideo_causal_qa.app.query_candidate_planning'
    assert importlib.util.find_spec(module) is not None, 'source-bound candidate planner is required'
    return importlib.import_module(module).plan_candidates


def setup(question='When does the ceremony appear?', *, starts=range(0, 30000, 1000), duration=30000):
    scope = ScopeContext('tenant', 'org', 'video', 'checksum', 'revision', 'pts', ('test:source',))
    context = SimpleNamespace(scope=scope, snapshot=SimpleNamespace(scope=scope,
        original_user_query_text=question, base_index_revision='base', index_generations=('generation',),
        search_span=GlobalTimeSpan(0, duration), adaptive_candidate_policy_id='policy'))
    rows = {f'e{start}': dict(id=f'e{start}', artifact_id=f'artifact-{start}', start_ms=start,
        end_ms=start + 100, modality='vlm', description='Stored fallible caption.') for start in starts}
    evidence = SimpleNamespace(rows=rows, images={key: 'image' for key in rows}, verified_transcripts=set())
    return context, evidence


def candidate(context, name='candidate', *, start=0, end=100, sources=('e0',), score=.95):
    return CandidateSpan(candidate_id=name, scope=context.scope, span=GlobalTimeSpan(start, end),
        base_index_revision='base', index_generations=('generation',),
        branch_contract_digests={'visual': 'contract'}, query_raw_scores={'visual': score},
        query_calibrated_scores={'visual': score}, query_ranks={'visual': 1}, seed_raw_scores={},
        seed_calibrated_scores={}, seed_ranks={}, branch_best_scores={'visual': score},
        branch_dynamic_thresholds={'visual': .6}, eligibility_refs=('original-eligibility',),
        query_fusion_score=.1, seed_rank_vote=0, retrieval_score=score,
        adaptive_candidate_policy_id='policy', qualified_count=1, truncation_status='complete',
        coverage_complete=True, provenance=('retrieval:source', *(f'evidence:{source}' for source in sources)))


def test_exact_candidate_is_retained_without_identity_or_data_mutation():
    context, evidence = setup()
    original = candidate(context)
    before = canonical_json(original)
    result = planner()((original,), context, evidence)
    assert isinstance(result, QualifiedCandidateSet)
    assert result.candidates == (original,)
    assert result.candidates[0] is original
    assert result.gaps == ()
    assert canonical_json(original) == before


def test_broad_candidate_splits_only_provenance_sources_and_preserves_temporal_event():
    context, evidence = setup(starts=(0, 1000, 18700, 19000, 21000, 29000))
    original = candidate(context, 'wide', start=0, end=30000, sources=('e18700', 'e19000', 'e21000'))
    before = canonical_json(original)
    result = planner()((original,), context, evidence)
    assert [(item.span.start_ms, item.span.end_ms) for item in result.candidates] == [
        (18700, 18800), (19000, 19100), (21000, 21100)]
    assert all(not item.coverage_complete for item in result.candidates)
    assert all(item.eligibility_refs == original.eligibility_refs for item in result.candidates)
    assert all(item.scope == original.scope and item.index_generations == original.index_generations for item in result.candidates)
    assert 'source_candidate_split' in result.gaps
    assert len({item.candidate_id for item in result.candidates}) == 3
    assert original.candidate_id not in {item.candidate_id for item in result.candidates}
    assert canonical_json(original) == before
    assert result == planner()((original,), context, evidence)


def test_whole_video_asr_source_is_not_promoted_to_visual_candidates():
    context, evidence = setup()
    evidence.rows['speech'] = dict(id='speech', start_ms=0, end_ms=30000, modality='asr',
                                  description='The ceremony is described.')
    original = candidate(context, 'whole-audio', start=0, end=30000, sources=('speech',))
    result = planner()((original,), context, evidence)
    assert result.candidates == ()
    assert 'unverified_candidates_omitted' in result.gaps


def test_broad_candidate_without_explicit_image_provenance_does_not_choose_first_eight():
    context, evidence = setup(starts=range(0, 1000, 100), duration=1000)
    original = candidate(context, start=0, end=1000, sources=())
    result = planner()((original,), context, evidence)
    assert not result.candidates
    assert 'unverified_candidates_omitted' in result.gaps


@pytest.mark.parametrize('question', ['Summarize the video.', 'What is the video about?',
    '视频讲什么？', '这个视频讲的是什么？', '概括视频', '总结视频', '视频主要内容是什么？'])
def test_overview_selects_eight_diverse_original_times_with_endpoints(question):
    context, evidence = setup(question, starts=range(0, 80000, 1000), duration=80000)
    original = candidate(context, start=0, end=100)
    before = canonical_json(original)
    result = planner()((original,), context, evidence)
    times = [item.span.start_ms for item in result.candidates]
    assert len(times) == len(set(times)) == 8
    assert min(times) == 0 and max(times) == 79000
    assert len({min(7, time // 10000) for time in times}) >= 6
    assert all(any((row['start_ms'], row['end_ms']) == (item.span.start_ms, item.span.end_ms)
                   for row in evidence.rows.values()) for item in result.candidates)
    assert 'bounded_overview_sampling' in result.gaps
    assert 'unverified_candidates_omitted' in result.gaps
    assert canonical_json(original) == before


def test_overview_generated_candidates_have_no_transferred_scores_or_authority():
    context, evidence = setup('Summarize the video.')
    original = candidate(context)
    result = planner()((original,), context, evidence)
    derived = [item for item in result.candidates if item.candidate_id != original.candidate_id]
    assert derived
    for item in derived:
        assert item.retrieval_score == item.query_fusion_score == item.seed_rank_vote == 0
        assert all(score == 0 for score in item.query_raw_scores.values())
        assert all(score == 0 for score in item.query_calibrated_scores.values())
        assert item.seed_raw_scores == item.seed_calibrated_scores == item.seed_ranks == {}
        assert item.eligibility_refs == ()
        assert not item.coverage_complete
        assert 'application:overview-selection:v1' in item.provenance
        assert 'retrieval:source' not in item.provenance
        assert len(item.branch_contract_digests) == 1
    assert len({tuple(item.branch_contract_digests.values()) for item in derived}) == len(derived)
    assert result == planner()((original,), context, evidence)


def test_specific_general_question_does_not_receive_overview_candidates():
    context, evidence = setup('What color is the square?')
    original = candidate(context)
    result = planner()((original,), context, evidence)
    assert result.candidates == (original,)
    assert 'bounded_overview_sampling' not in result.gaps


def test_overview_requires_an_existing_retrieved_exemplar():
    context, evidence = setup('Summarize the video.')
    result = planner()((), context, evidence)
    assert result.candidates == ()
    assert result.qualified_count == 0


@pytest.mark.parametrize('field,value', [('scope', 'other'), ('base_index_revision', 'other'),
                                       ('index_generations', ('other',))])
def test_candidate_scope_or_index_mismatch_is_rejected(field, value):
    context, evidence = setup()
    if field == 'scope':
        value = replace(context.scope, video_id='other')
    wrong = replace(candidate(context), **{field: value})
    with pytest.raises(ContractError) as caught:
        planner()((wrong,), context, evidence)
    assert caught.value.code == ErrorCode.REVISION_MISMATCH


def test_duplicate_spans_fold_without_folding_distinct_times():
    context, evidence = setup()
    first = candidate(context, 'first')
    duplicate = candidate(context, 'duplicate')
    later = candidate(context, 'later', start=1000, end=1100, sources=('e1000',))
    result = planner()((later, first, duplicate), context, evidence)
    assert [item.candidate_id for item in result.candidates] == ['first', 'later']
    assert result.candidates[0] is first


def test_limit_is_eight_without_implicit_top_four_truncation():
    context, evidence = setup(starts=range(0, 12000, 1000), duration=12000)
    originals = tuple(candidate(context, f'c{start}', start=start, end=start + 100,
        sources=(f'e{start}',), score=1 - start / 100000) for start in range(0, 12000, 1000))
    result = planner()(originals, context, evidence)
    assert len(result.candidates) == 8
    assert 'unverified_candidates_omitted' in result.gaps
    assert result.qualified_count == 12


@pytest.mark.parametrize('question', ['When does the first ceremony appear?', 'When are all ceremonies shown?'])
def test_strict_first_and_all_paths_are_returned_unchanged(question):
    context, evidence = setup(question)
    original = candidate(context, start=0, end=30000, sources=('e0',))
    result = planner()((original,), context, evidence)
    assert result.candidates == (original,)
    assert result.candidates[0] is original
    assert result.gaps == ()


def test_independent_audio_sources_are_kept_for_audio_question():
    context, evidence = setup('What did the narrator say?', starts=())
    evidence.rows['speech'] = dict(id='speech', start_ms=1000, end_ms=2000, modality='asr', description='Hello.')
    evidence.verified_transcripts = {'speech'}
    original = candidate(context, start=0, end=30000, sources=('speech',))
    result = planner()((original,), context, evidence)
    assert [(item.span.start_ms, item.span.end_ms) for item in result.candidates] == [(1000, 2000)]
    assert result.candidates[0].coverage_complete is False


def test_exact_retrieved_span_wins_over_split_child_without_changing_its_id():
    context, evidence = setup(starts=(0, 18700))
    wide = candidate(context, 'wide', start=0, end=30000, sources=('e18700',))
    exact = candidate(context, 'event', start=18700, end=18800, sources=('e18700',))
    result = planner()((wide, exact), context, evidence)
    assert result.candidates == (exact,)
    assert result.candidates[0] is exact


def test_overview_reserves_representative_coverage_before_semantic_hits():
    context, evidence = setup('Summarize the video.', starts=range(0, 80000, 1000), duration=80000)
    hits = tuple(candidate(context, f'hit-{start}', start=start, end=start + 100,
        sources=(f'e{start}',), score=.99 - start / 100000) for start in (1000, 2000, 3000))
    result = planner()(hits, context, evidence)
    starts = [item.span.start_ms for item in result.candidates]
    assert len(starts) == 8
    assert starts[0] == 0 and starts[-1] == 79000
    assert sum(time >= 16000 for time in starts) >= 5
    assert {'hit-1000', 'hit-2000'}.issubset({item.candidate_id for item in result.candidates})
    assert 'hit-3000' not in {item.candidate_id for item in result.candidates}


@pytest.mark.parametrize('limit', [1, 2, 4, 8])
def test_overview_configured_limit_preserves_source_intervals(limit):
    context, evidence = setup('What is the video about?')
    result = planner()((candidate(context),), context, evidence, limit=limit)
    assert len(result.candidates) == limit
    assert result.candidates[0].span.start_ms == 0
    if limit > 1:
        assert result.candidates[-1].span.start_ms == 29000


@pytest.mark.parametrize('limit', [0, 9, True, 2.5])
def test_invalid_limits_are_rejected(limit):
    context, evidence = setup()
    with pytest.raises(ValueError):
        planner()((candidate(context),), context, evidence, limit=limit)


def test_mixed_temporal_and_overview_question_does_not_diversify():
    context, evidence = setup('执绋礼出现在什么时候，讲的是什么？')
    original = candidate(context)
    assert planner()((original,), context, evidence).candidates == (original,)


@pytest.mark.parametrize('field,value', [('video_id', 'other-video'), ('source_checksum', 'other-checksum'),
                                       ('revision_id', 'other-revision'), ('timeline_version', 'other-pts')])
def test_cross_source_rows_cannot_seed_representatives(field, value):
    context, evidence = setup('Summarize the video.')
    evidence.rows['e1000'][field] = value
    with pytest.raises(ContractError) as caught:
        planner()((candidate(context),), context, evidence)
    assert caught.value.code == ErrorCode.REVISION_MISMATCH


def test_duplicate_source_spans_do_not_reduce_overview_diversity():
    context, evidence = setup('Summarize the video.', starts=range(0, 80000, 1000), duration=80000)
    evidence.rows['copy'] = {**evidence.rows['e0'], 'id': 'copy'}
    evidence.images['copy'] = 'image'
    result = planner()((candidate(context),), context, evidence)
    assert len({(item.span.start_ms, item.span.end_ms) for item in result.candidates}) == 8


def test_planning_does_not_mutate_evidence_rows():
    context, evidence = setup('Summarize the video.')
    before = canonical_json(evidence.rows)
    planner()((candidate(context),), context, evidence)
    assert canonical_json(evidence.rows) == before


@pytest.mark.parametrize('question', ['When does the ceremony appear?', 'What color is the ceremony flag?'])
def test_exact_retrieval_hits_take_capacity_before_broad_source_children(question):
    starts = (0, 18700, 19000, 19300, 19700, 20000, 20300, 20700, 21000)
    context, evidence = setup(question, starts=starts)
    broad = candidate(context, 'broad-unrelated', start=0, end=30000, sources=('e0',), score=1.)
    exact = tuple(candidate(context, f'event-{start}', start=start, end=start + 100,
        sources=(f'e{start}',), score=.9) for start in starts[1:])
    result = planner()((broad, *exact), context, evidence)
    assert [item.candidate_id for item in result.candidates] == [item.candidate_id for item in exact]
    assert all(item is exact[index] for index, item in enumerate(result.candidates))
    assert result.qualified_count == 9
    assert 'unverified_candidates_omitted' in result.gaps


def test_general_factual_query_keeps_source_children_when_exact_hits_leave_capacity():
    context, evidence = setup('What color is the flag?', starts=(0, 18700, 21000))
    broad = candidate(context, 'broad', start=0, end=30000, sources=('e0',))
    exact = candidate(context, 'event', start=18700, end=18800, sources=('e18700',))
    result = planner()((broad, exact), context, evidence)
    assert [item.span.start_ms for item in result.candidates] == [18700, 0]
    assert result.candidates[0] is exact
    assert 'unverified_candidates_omitted' not in result.gaps


@pytest.mark.parametrize('question', ['这个视频主要讲了什么？', '这个视频讲的是什么？',
    '视频主要讲了什么？', '总结一下这个视频', '这段视频主要讲述了什么？'])
def test_chinese_video_overviews_cover_original_first_and_last_sources(question):
    context, evidence = setup(question, starts=range(0, 80000, 1000), duration=80000)
    hit = candidate(context, 'middle-hit', start=30000, end=30100, sources=('e30000',))
    result = planner()((hit,), context, evidence)
    assert len(result.candidates) == 8
    assert result.candidates[0].span.start_ms == 0
    assert result.candidates[-1].span.start_ms == 79000
    assert 'bounded_overview_sampling' in result.gaps


@pytest.mark.parametrize('question', ['执绋礼讲的是什么？', '讲的是什么？', '执绋礼的主要内容是什么？'])
def test_specific_content_question_without_video_or_summary_is_not_overview(question):
    context, evidence = setup(question)
    hit = candidate(context, 'ceremony-hit', start=19000, end=19100, sources=('e19000',))
    result = planner()((hit,), context, evidence)
    assert result.candidates == (hit,)
    assert 'bounded_overview_sampling' not in result.gaps


def test_temporal_exact_hits_exclude_broad_asr_derived_child_even_with_free_capacity():
    starts = (12000, 18700, 19000, 19300, 19700, 20000, 20700, 21000)
    context, evidence = setup(starts=starts)
    evidence.rows['speech'] = dict(id='speech', start_ms=0, end_ms=30000,
        modality='asr', description='Narration of the ceremony.')
    wide = candidate(context, 'whole-video-asr', start=0, end=30000, sources=('speech', 'e12000'), score=1.)
    exact = tuple(candidate(context, f'event-{start}', start=start, end=start + 100,
        sources=(f'e{start}',), score=.9) for start in starts[1:])
    result = planner()((wide, *exact), context, evidence)
    assert result.candidates == exact
    assert len(result.candidates) == 7
    assert result.qualified_count == 8
    assert 'unverified_candidates_omitted' in result.gaps


def test_temporal_split_fallback_survives_when_no_exact_candidate_is_checkable():
    context, evidence = setup(starts=(12000, 18700, 19000, 21000))
    wide = candidate(context, 'broad', start=0, end=30000, sources=('e18700', 'e19000', 'e21000'))
    result = planner()((wide,), context, evidence)
    assert [item.span.start_ms for item in result.candidates] == [18700, 19000, 21000]
    assert all(item.candidate_id != wide.candidate_id and not item.coverage_complete for item in result.candidates)
    assert result.gaps == ('source_candidate_split',)
