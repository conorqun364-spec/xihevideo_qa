"""Answer generation uses the same live query guards as other model work."""
from datetime import timedelta

import pytest

from xihevideo_causal_qa.runtime.errors import ExecutionStatus
from tests.causal.test_react_workflow import setup, execute


def test_exhausted_model_turns_prevent_answer_generation():
    f = setup(text='When did the vehicle stop?')
    calls = []

    def generator(payload):
        calls.append(payload)
        return {'answer_text': 'Must not publish.', 'evidence_refs': ['evidence:stop']}

    answer = execute(f, max_model_turns=1, port_overrides={
        'model': lambda value: {'action': value['allowed_actions'][0]},
        'deterministic_actions': True, 'answer_generator': generator})
    assert not calls
    assert 'budget_exhausted' in answer.gaps
    assert f.repo.get_run(f.run.run_id).status is ExecutionStatus.BUDGET_EXHAUSTED


def test_deadline_crossed_inside_generator_discards_returned_text():
    f = setup(text='When did the vehicle stop?')
    calls = []

    def generator(payload):
        calls.append(payload)
        f.engine.clock = lambda: f.context.snapshot.deadline + timedelta(seconds=1)
        return {'answer_text': 'Must not publish.', 'evidence_refs': ['evidence:stop']}

    answer = execute(f, port_overrides={'answer_generator': generator})
    assert len(calls) == 1
    assert answer.answer_text != 'Must not publish.'
    assert 'deadline_exceeded' in answer.gaps
    assert not answer.citations


def test_operational_verification_failure_does_not_start_generator():
    f = setup(failure='verify_video_candidate')
    calls = []
    answer = execute(f, port_overrides={'answer_generator': calls.append})
    assert not calls
    assert 'provider_unavailable' in answer.gaps


@pytest.mark.parametrize('damage', ['foreign_source', 'sparse_row'])
def test_generation_context_excludes_rows_rejected_by_claim_validation(damage):
    f = setup()
    seen = []

    def directional(step, request, context):
        ref = f'evidence:{step.direction}'
        row = dict(evidence_ref=ref, start_ms=step.span.start_ms, end_ms=step.span.end_ms,
            subject_refs=['vehicle-1'], relation='mechanism', causal_level='observed_mechanism',
            description='Verified interaction.')
        if step.direction == 'target':
            if damage == 'foreign_source':
                row['source_checksum'] = 'sha256:other-video'
            else:
                row.pop('relation')
        return dict(status='succeeded', rows=(row,), evidence_refs=(ref,), gaps=(),
                    coverage_complete=True, provenance=('fixture:answer-context',))

    def generator(payload):
        seen.append(payload)
        return dict(answer_text='The visible interaction explains the stop.', evidence_refs=['evidence:before'])

    answer = execute(f, port_overrides={'answer_generator': generator},
                     evidence_overrides={'directional_provider': directional})
    assert answer.answer_status.value == 'answered_with_limitations'
    assert len(seen) == 1
    assert 'evidence:target' not in seen[0]['verified_evidence_refs']
    assert all(row['evidence_ref'] != 'evidence:target' for row in seen[0]['context_claims'])
    assert f.repo.get_run(f.run.run_id).is_terminal
