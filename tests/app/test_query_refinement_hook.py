from tests.causal.test_react_workflow import setup, execute
from xihevideo_causal_qa.query.causal.candidate_ranking import QualifiedCandidateSet
import pytest


def test_refinement_only_runs_after_initial_candidates_cannot_be_confirmed():
    from xihevideo_causal_qa.query.workflow import QueryPorts
    f = setup(text='When did the vehicle stop?', rejected=(1,))
    calls = []
    def refine(candidates, context):
        calls.append((len(candidates), context.snapshot.original_user_query_text))
        return QualifiedCandidateSet((), (), 0, ('bounded_query_frame_sampling',))
    answer = execute(f, port_overrides={'refine_candidates': refine})
    assert calls == [(1, 'When did the vehicle stop?')]
    assert not answer.occurrences
    assert 'bounded_query_frame_sampling' in answer.gaps
    good = setup(text='When did the vehicle stop?')
    execute(good, port_overrides={'refine_candidates': lambda *_: (_ for _ in ()).throw(AssertionError('unnecessary refinement'))})


def test_empty_refinement_does_not_abandon_deferred_original_candidates():
    f = setup(text='When did the vehicle stop?', count=3, rejected=(1, 2))
    answer = execute(f, verification_limit=4, port_overrides={
        'refine_candidates': lambda *_: QualifiedCandidateSet((), (), 0, ())})
    assert answer.occurrences
    assert f.invoker.calls.count('verify_video_candidate') == 3


def test_failed_vector_fallback_still_attempts_source_refinement():
    from types import SimpleNamespace
    f = setup(text='When did the vehicle stop?', rejected=(1,), failure='search_video_embeddings')
    calls = []
    def refine(*args):
        calls.append(True)
        return QualifiedCandidateSet((), (), 0, ())
    embedding = SimpleNamespace(policy=SimpleNamespace(verification_candidate_cap=8))
    answer = execute(f, embedding_enabled=True, port_overrides={
        'embedding_facade': embedding, 'refine_candidates': refine,
        'model': lambda payload: dict(action=payload['allowed_actions'][0], requested_policy='skip_embedding')})
    assert calls == [True]
    assert 'provider_unavailable' in answer.gaps


@pytest.mark.parametrize('code', ['provider_unavailable', 'observation_invalid'])
def test_refinement_service_failure_preserves_remaining_original_candidate(code):
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
    f = setup(text='When did the vehicle stop?', count=3, rejected=(1, 2))
    def refine(*args):
        raise ContractError(ErrorCode(code), 'refinement unavailable')
    answer = execute(f, verification_limit=4, port_overrides={'refine_candidates': refine})
    assert len(answer.occurrences) == 1
    assert f.invoker.calls.count('verify_video_candidate') == 3
    assert code in answer.gaps
