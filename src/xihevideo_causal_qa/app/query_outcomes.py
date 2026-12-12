"""Public outcome projection preserves technical failure versus evidence refusal."""
from collections.abc import Mapping
from datetime import datetime, timezone

from xihevideo_causal_qa.query.causal.answer_renderer import unresolved_text


TECHNICAL_FAILURES = frozenset({
    'provider_unavailable', 'deadline_exceeded', 'budget_exhausted', 'observation_invalid',
    'query_provider_failed', 'query_source_invalid', 'database_unavailable', 'timeout',
    'invalid_response', 'transport_error', 'http_error', 'not_configured',
    'causal_capability_unavailable', 'revision_mismatch', 'timeline_mismatch',
    'retrieval_contract_mismatch', 'contract_invalid', 'invalid_phase_transition',
    'replay_incomplete', 'index_not_ready', 'manifest_invalid', 'definition_invalid',
})

SEMANTIC_FAILURES = frozenset({
    'candidate_unverified', 'sufficiency_failed', 'causal_evidence_incomplete',
    'cancelled',
})


def final_reason_code(query):
    """Read the controller receipt, or its verified saved-query projection."""
    envelope = query.get('envelope')
    receipt = envelope.get('sufficiency_receipt') if isinstance(envelope, Mapping) else None
    reason = receipt.get('reason_code') if isinstance(receipt, Mapping) else None
    if not isinstance(reason, str) or not reason:
        reason = query.get('final_reason_code')
    return reason if isinstance(reason, str) and reason else None


def failure_code(query):
    if query.get('status') in {'succeeded', 'answered', 'answered_with_limitations', 'completed'}:
        return None
    # A post-workflow application failure (e.g. broken replay dependencies)
    # still wins over a semantic receipt produced before that failure.
    error = query.get('error')
    if isinstance(error, str) and error in TECHNICAL_FAILURES:
        return error
    reason = final_reason_code(query)
    if reason in TECHNICAL_FAILURES:
        return reason
    if reason in SEMANTIC_FAILURES:
        return None
    codes = [query.get('error'), query.get('failure_code'), *(query.get('gaps') or ())]
    return next((code for code in codes if isinstance(code, str) and code in TECHNICAL_FAILURES), None)


def project_outcome(query, diagnostics=None):
    value = dict(query)
    code = failure_code(query)
    if code and query.get('status') not in {'cancelled', 'interrupted', 'pending', 'running'}:
        value.update(status='failed', failure_code=code, error=code, answer_status='failed', citations=[],
                     answer=unresolved_text(query.get('question', ''), reason=code))
    else:
        value['failure_code'] = code
        value['answer_status'] = ('answered_with_limitations' if query.get('gaps') else 'answered') if (
            query.get('status') in {'succeeded', 'completed', 'answered', 'answered_with_limitations'}) else query.get('status')
    if diagnostics is None:
        pending = query.get('status') in {'pending', 'running'}
        try:
            start = datetime.fromisoformat(query['created_at'])
            end = datetime.now(timezone.utc) if pending else datetime.fromisoformat(query['updated_at'])
            elapsed = max(0, (end - start).total_seconds() * 1000)
        except (KeyError, ValueError, TypeError):
            elapsed = 0
        diagnostics = dict(stage='queued' if pending else value['status'], elapsed_ms=round(elapsed, 2),
                           stages=[], complete=not pending)
    value['diagnostics'] = diagnostics
    return value
