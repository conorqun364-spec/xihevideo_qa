from dataclasses import replace
from importlib import import_module

import pytest

from xihevideo_causal_qa.query import intent_router
from xihevideo_causal_qa.runtime.errors import ContractError
from tests.causal.test_localization_facade import make_context


@pytest.mark.parametrize('text,kind', [
    ('Why did the vehicle stop?', 'cause'), ('What caused the stop?', 'cause'),
    ('What happened as a result?', 'result'), ('What was the purpose of stopping?', 'purpose'),
    ('Who stopped the machine?', 'identity'), ('What if it had not stopped?', 'counterfactual'),
    ('What was his hidden intention?', 'hidden_intent'), ('When did it stop?', 'temporal_localization'),
    ('Describe the video.', 'general'), ('为什么停车？', 'cause'),
    ('什么时候停车？', 'temporal_localization'), ('为了什么停车？', 'purpose'),
])
def test_question_kind_uses_original_text(text, kind):
    assert hasattr(intent_router, 'classify_question_kind'), 'deterministic routing is missing'
    assert intent_router.classify_question_kind(text).value == kind


def phase2_module(name):
    from importlib.util import find_spec
    path = f'xihevideo_causal_qa.query.{name}'
    assert find_spec(path) is not None, f'missing Phase 2 module: {name}'
    return import_module(path)


@pytest.mark.parametrize('kind,order', [
    ('cause', ('before', 'target', 'after')),
    ('purpose', ('target', 'after', 'before')),
    ('result', ('after', 'target', 'before')),
    ('identity', ('target', 'after', 'before')),
    ('counterfactual', ('target', 'before', 'after')),
    ('hidden_intent', ('target', 'before', 'after')),
    ('temporal_localization', ('target',)),
])
def test_temporal_plan_exact_order_and_clipped_atomic_spans(kind, order):
    module = phase2_module('causal.temporal_plan')
    from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
    plan = module.build_temporal_plan(kind, GlobalTimeSpan(1000, 2000), GlobalTimeSpan(0, 3000))
    assert tuple(item.direction for item in plan.steps) == order
    assert all(0 <= item.span.start_ms < item.span.end_ms <= 3000 for item in plan.steps)
    assert plan.media_allowed is (kind != 'hidden_intent')


def test_verify_and_fallback_share_budget_without_reset():
    module = phase2_module('causal.candidate_verifier')
    budget = module.VerificationBudget(2)
    assert budget.schedule('first')
    assert not budget.schedule('first')
    assert budget.use_fallback()
    assert not budget.use_fallback()
    assert budget.schedule('second')
    assert not budget.schedule('third')
    assert budget.used == 2


def test_frozen_flags_are_validated_and_digest_bound():
    module = phase2_module('query_snapshot')
    config = module.QueryConfig(progressive_causal_qa_enabled=True)
    with pytest.raises((AttributeError, TypeError)):
        config.embedding_enabled = False
    assert config.digest() != replace(config, embedding_enabled=False).digest()
    with pytest.raises(ContractError):
        module.QueryConfig(verification_limit=0)


def test_controller_unresolved_is_issued_without_claiming_evidence():
    module = phase2_module('causal.phase_controller')
    context = make_context()
    controller = module.CausalPhaseController(context.snapshot, controller_id='controller',
        trace_id='trace', provenance=('test:phase2',))
    answer = controller.unresolved(controller.initial_state(), reason='localization_unavailable',
        gaps=('provider_unavailable',), now=context.created_at)
    assert answer.answer_status.value == 'unresolved'
    assert answer.occurrences == ()
    assert answer.gaps == ('provider_unavailable',)
    assert not answer.sufficiency_receipt.passed
    assert controller.is_issued_answer(answer)
