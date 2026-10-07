from collections.abc import Mapping
from dataclasses import dataclass
import math

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import AnswerStatus, BoundaryPrecision
from xihevideo_causal_qa.query.intent_router import QuestionKind
from xihevideo_causal_qa.query.causal.temporal_plan import ORDERS
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


@dataclass(frozen=True, slots=True)
class AnswerAudit:
    passed: bool
    reason: str
    evidence_refs: tuple[str, ...]
    gaps: tuple[str, ...]
    causal_level: str | None
    claims: tuple

    def digest(self):
        return sha256_digest(self)


def _valid_claim_row(row, *, direction, occurrence, packet, search_span, levels, relations, subjects):
    """Validate a claim against packet lineage and the selected anchor interval."""
    if not isinstance(row, Mapping):
        return False
    evidence_ref = row.get("evidence_ref")
    packet_refs = set(packet.evidence_refs)
    if not isinstance(evidence_ref, str) or evidence_ref not in packet_refs:
        return False
    start_ms = row.get("start_ms")
    end_ms = row.get("end_ms")
    if (
        type(start_ms) is not int
        or type(end_ms) is not int
        or not search_span.start_ms <= start_ms < end_ms <= search_span.end_ms
    ):
        return False
    if direction == "before" and end_ms > occurrence.span.start_ms:
        return False
    if direction == "target" and (
        start_ms < occurrence.span.start_ms or end_ms > occurrence.span.end_ms
    ):
        return False
    if direction == "after" and start_ms < occurrence.span.end_ms:
        return False
    row_scope = row.get("scope")
    if isinstance(row_scope, Mapping):
        try:
            row_scope = ScopeContext(**row_scope)
        except (TypeError, ValueError):
            return False
    if row_scope is not None and row_scope != packet.scope:
        return False
    for field in ('source_checksum', 'timeline_version', 'revision_id', 'video_id', 'tenant_id', 'organization_id'):
        if field in row and row[field] != getattr(packet.scope, field):
            return False
    source_refs = row.get("source_refs")
    if source_refs is not None and (
        not isinstance(source_refs, (tuple, list)) or evidence_ref not in source_refs
    ):
        return False
    row_subjects = row.get("subject_refs", ())
    if not isinstance(row_subjects, (tuple, list)) or any(not isinstance(item, str) for item in row_subjects):
        return False
    return (
        row.get("causal_level") in levels
        and isinstance(row.get("description"), str)
        and bool(row["description"].strip())
        and row.get("relation") in relations
        and bool(subjects)
        and bool(subjects.intersection(row_subjects))
    )


def check_sufficiency(kind, occurrences, packet, authority, *, gaps=()):
    kind = QuestionKind(kind)
    missing = list(gaps)
    anchor_refs = tuple(
        dict.fromkeys(ref for item in occurrences for ref in item.supporting_evidence_ids)
    )
    if not occurrences or any(not authority.is_issued_occurrence(item) for item in occurrences):
        return AnswerAudit(False, 'selected_anchor_missing_or_stale', anchor_refs, tuple(missing), None, ())
    if any(item.contradicting_evidence_ids for item in occurrences):
        return AnswerAudit(False, 'critical_evidence_conflict', anchor_refs, tuple(missing), None, ())
    if kind is QuestionKind.TEMPORAL_LOCALIZATION:
        return AnswerAudit(True, 'verified_localizations', anchor_refs, tuple(missing), None, ())
    if packet is None or packet.target_occurrence_id != occurrences[0].occurrence_id:
        return AnswerAudit(False, 'causal_packet_missing', anchor_refs, tuple(missing), None, ())
    if packet.scope != authority.snapshot.scope or packet.query_snapshot_id != authority.snapshot.query_snapshot_id:
        return AnswerAudit(False, 'stale_packet', anchor_refs, tuple(missing), None, ())
    # Both lineages enter the receipt, but claims must resolve through the
    # validated packet; anchor verification remains an independent final gate.
    refs = tuple(dict.fromkeys((*anchor_refs, *packet.evidence_refs)))
    missing.extend(packet.gaps)
    if any(row.get('conflicts') for direction in ('before', 'target', 'after') for row in getattr(packet, direction)):
        return AnswerAudit(False, 'critical_evidence_conflict', refs, tuple(missing), None, ())
    for direction in ORDERS[kind]:
        if not getattr(packet, direction):
            missing.append(f'{direction}_missing')
    if any(f'{direction}_missing' in missing for direction in ORDERS[kind]):
        return AnswerAudit(False, 'minimum_evidence_missing', refs, tuple(dict.fromkeys(missing)), None, ())
    direction = 'before' if kind is QuestionKind.CAUSE else 'after' if kind is QuestionKind.RESULT else 'target'
    levels = ('reported',) if kind in (QuestionKind.HIDDEN_INTENT, QuestionKind.COUNTERFACTUAL) else ('observed_mechanism', 'reported', 'inferred_explanation')
    relations = {
        QuestionKind.CAUSE: ('mechanism', 'reported', 'explanation'),
        QuestionKind.PURPOSE: ('reported', 'explanation', 'mechanism'),
        QuestionKind.RESULT: ('outcome', 'reported', 'mechanism'),
        QuestionKind.IDENTITY: ('identity', 'reported'),
        QuestionKind.COUNTERFACTUAL: ('reported',),
        QuestionKind.HIDDEN_INTENT: ('reported',),
    }[kind]
    subjects = set(occurrences[0].subject_refs)
    claims = tuple(
        row
        for row in getattr(packet, direction)
        if _valid_claim_row(
            row,
            direction=direction,
            occurrence=occurrences[0],
            packet=packet,
            search_span=authority.snapshot.search_span,
            levels=levels,
            relations=relations,
            subjects=subjects,
        )
    )
    if not claims:
        return AnswerAudit(
            False,
            'claim_evidence_missing',
            refs,
            tuple(dict.fromkeys(missing)),
            None,
            (),
        )
    level = next(level for level in levels if any(row['causal_level'] == level for row in claims))
    claims = tuple(row for row in claims if row['causal_level'] == level)
    if any(item.boundary_precision is BoundaryPrecision.COARSE for item in occurrences):
        missing.append('coarse_boundary')
    if not packet.coverage_complete and not missing:
        missing.append('coverage_incomplete')
    return AnswerAudit(True, 'minimum_evidence_satisfied', refs,
        tuple(dict.fromkeys(missing)), level, claims)


def before_final_answer(audit, occurrences, authority):
    return audit.passed and bool(occurrences) and all(
        authority.is_issued_occurrence(item) and set(item.supporting_evidence_ids).issubset(audit.evidence_refs)
        for item in occurrences
    ) and all(row['evidence_ref'] in audit.evidence_refs for row in audit.claims)


def render_answer(controller, state, receipt, audit, occurrences, kind):
    occurrence_citations = tuple(
        dict(
            occurrence_id=item.occurrence_id,
            start_ms=item.span.start_ms,
            end_ms=item.span.end_ms,
            timeline_version=item.scope.timeline_version,
            precision=item.boundary_precision.value,
            evidence_refs=item.supporting_evidence_ids,
        )
        for item in occurrences
    )
    claim_citations = tuple(
        dict(
            claim=row["description"],
            evidence_ref=row["evidence_ref"],
            start_ms=row["start_ms"],
            end_ms=row["end_ms"],
            timeline_version=occurrences[0].scope.timeline_version,
            relation=row["relation"],
            causal_level=row["causal_level"],
        )
        for row in audit.claims
    )
    citations = (*occurrence_citations, *claim_citations)
    spans = '; '.join(
        f'Approximately {math.floor(item.span.start_ms/1000)}-{math.ceil(item.span.end_ms/1000)}s'
        if item.boundary_precision is BoundaryPrecision.COARSE else f'{item.span.start_ms/1000:g}-{item.span.end_ms/1000:g}s'
        for item in occurrences)
    prefix = {'reported': 'The recorded report states: ', 'observed_mechanism': 'The observed mechanism is: ',
              'inferred_explanation': 'A possible explanation is: '}.get(audit.causal_level, '')
    text = spans + ('. ' + prefix + ' '.join(row['description'] for row in audit.claims) if audit.claims else '')
    gaps = tuple(dict.fromkeys((*audit.gaps, *(('coarse_boundary',) if any(item.boundary_precision is BoundaryPrecision.COARSE for item in occurrences) else ()))))
    return controller.issue_answer_envelope(state, receipt,
        answer_status=AnswerStatus.ANSWERED_WITH_LIMITATIONS if gaps else AnswerStatus.ANSWERED,
        occurrences=occurrences, provenance=('query:answer-renderer:v1',), answer_text=text,
        question_kind=kind.value, causal_level=audit.causal_level, gaps=gaps, citations=citations)
