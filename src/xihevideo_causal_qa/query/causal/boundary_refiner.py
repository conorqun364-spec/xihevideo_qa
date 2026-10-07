from xihevideo_causal_qa.query.causal.contracts import BoundaryPrecision
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.contracts import sha256_digest


def refine_boundary(occurrence, payload, authority, now):
    boundary = payload.get('boundary_refinement', {})
    if set(boundary) != {'candidate_id', 'start_ms', 'end_ms', 'precision'}:
        raise ContractError(ErrorCode.OBSERVATION_INVALID, 'refiner field whitelist violation')
    span = GlobalTimeSpan(boundary['start_ms'], boundary['end_ms'])
    if (boundary['candidate_id'] not in occurrence.member_observation_ids or
        span.start_ms < occurrence.span.start_ms or span.end_ms > occurrence.span.end_ms or
        payload.get('status') != 'succeeded'):
        raise ContractError(ErrorCode.OBSERVATION_INVALID, 'refiner cannot change the event window or identity')
    return authority.issue_confirmed_occurrence(occurrence_revision=occurrence.occurrence_revision + 1,
        canonical_event_id=occurrence.canonical_event_id, span=span, action_type=occurrence.action_type,
        subject_refs=occurrence.subject_refs, object_refs=occurrence.object_refs,
        member_observation_ids=occurrence.member_observation_ids,
        supporting_evidence_ids=tuple(dict.fromkeys((*occurrence.supporting_evidence_ids, *payload['source_refs']))),
        contradicting_evidence_ids=occurrence.contradicting_evidence_ids,
        verification_aggregate_id=occurrence.verification_aggregate_id,
        boundary_refinement_result_id=sha256_digest(boundary), boundary_precision=BoundaryPrecision(boundary['precision']),
        created_at=now, additional_provenance=('query:boundary-refinement:v1',))
