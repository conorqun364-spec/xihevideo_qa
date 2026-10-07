from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import validate_revision_scope
from xihevideo_causal_qa.tools.causal.contracts import (
    CausalEvidencePacket,
    CausalEvidenceRequest,
    SufficiencyDecision,
    TemporalEvidenceRequest,
    TemporalEvidenceResult,
    TrustedQueryContext,
    require_facade_status,
)


_CAUSAL_FIELDS = frozenset(
    {
        "status",
        "before",
        "target",
        "after",
        "coverage_complete",
        "gaps",
        "evidence_refs",
        "provenance",
    }
)
_TEMPORAL_FIELDS = frozenset(
    {
        "status",
        "before",
        "after",
        "coverage_complete",
        "gaps",
        "evidence_refs",
        "provenance",
    }
)


def _validate_payload(payload: Mapping[str, Any], fields: frozenset[str]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "evidence result must be a mapping")
    actual = set(payload)
    if actual != fields:
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "evidence result violates its field ownership whitelist",
            details={
                "missing_fields": tuple(sorted(fields - actual)),
                "forbidden_fields": tuple(sorted(actual - fields)),
            },
        )
    return dict(payload)


def _require_coverage_complete(payload: Mapping[str, Any]) -> bool:
    value = payload["coverage_complete"]
    if type(value) is not bool:
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "evidence coverage_complete must be boolean",
        )
    return value


class EvidenceFacade:
    def __init__(
        self,
        *,
        causal_provider: Callable[[CausalEvidenceRequest, TrustedQueryContext], Mapping[str, Any]],
        temporal_provider: Callable[[TemporalEvidenceRequest, TrustedQueryContext], Mapping[str, Any]],
        directional_provider: Callable | None = None,
        media_provider: Callable | None = None,
    ) -> None:
        if not callable(causal_provider) or not callable(temporal_provider):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "evidence providers must be callable")
        self._causal_provider = causal_provider
        self._temporal_provider = temporal_provider
        self._directional_provider = directional_provider
        self._plans = {}
        self._steps = {}
        self._direction_results = {}
        self._media_provider = media_provider
        self._media_bindings = {}
        self._media_done = set()

    def bind_media(self, request_id, stage, span, anchor, context, *, question_kind, max_span_ms):
        from xihevideo_causal_qa.query.intent_router import QuestionKind
        if (QuestionKind(question_kind) is QuestionKind.HIDDEN_INTENT or stage not in ('context', 'analyze') or
            span.end_ms - span.start_ms > max_span_ms or span.start_ms < context.snapshot.search_span.start_ms or
            span.end_ms > context.snapshot.search_span.end_ms or anchor.query_snapshot_id != context.snapshot.query_snapshot_id):
            raise ContractError(ErrorCode.INVALID_PHASE_TRANSITION, 'media enrichment scope is forbidden')
        key = (context.snapshot.query_snapshot_id, anchor.occurrence_id)
        if (key, stage) in self._media_done or (stage == 'analyze' and (key, 'context') not in self._media_done):
            raise ContractError(ErrorCode.INVALID_PHASE_TRANSITION, 'media enrichment is one-shot and ordered')
        self._media_bindings[(key, request_id)] = (stage, span)

    def _media_evidence(self, request, context, key):
        stage, span = self._media_bindings[(key, request.request_id)]
        if (key, stage) in self._media_done:
            raise ContractError(ErrorCode.INVALID_PHASE_TRANSITION, 'duplicate media invocation')
        self._media_done.add((key, stage))
        if self._media_provider is None:
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'media provider is not configured')
        payload = _validate_payload(self._media_provider(stage, span, request, context), _CAUSAL_FIELDS)
        status = require_facade_status(payload['status'])
        complete = _require_coverage_complete(payload)
        rows = {direction: tuple(payload[direction]) for direction in ('before', 'target', 'after')}
        refs = tuple(payload['evidence_refs'])
        for direction, items in rows.items():
            planned = next((step.span for step in self._plans[key].steps if step.direction == direction), None)
            for row in items:
                if (planned is None or row.get('evidence_ref') not in refs or
                    not span.start_ms <= row.get('start_ms', -1) < row.get('end_ms', -1) <= span.end_ms or
                    not planned.start_ms <= row['start_ms'] < row['end_ms'] <= planned.end_ms):
                    raise ContractError(ErrorCode.OBSERVATION_INVALID, 'media evidence escaped the bounded interval')
        previous = self._direction_results[key]
        if stage == 'analyze' and status is ExecutionStatus.SUCCEEDED and complete:
            for item in previous:
                direction = item['search_direction']
                item[direction] = (*item[direction], *rows[direction])
                item['source_refs'] = tuple(dict.fromkeys((*item['source_refs'], *refs)))
        gaps = tuple(dict.fromkeys((*payload['gaps'], *(gap for item in previous for gap in item['coverage']['gaps']))))
        complete = complete and status is ExecutionStatus.SUCCEEDED and not gaps
        return CausalEvidencePacket(request.target_occurrence_id, context.snapshot.query_snapshot_id, context.scope,
            ExecutionStatus.SUCCEEDED if complete else ExecutionStatus.PARTIAL,
            *(tuple(row for item in previous for row in item[direction]) for direction in ('before', 'target', 'after')),
            complete, gaps if complete or gaps else ('media_provider_incomplete',),
            tuple(dict.fromkeys((*refs, *(ref for item in previous for ref in item['source_refs'])))), ('evidence:bounded-media-v1',))

    def bind_plan(self, plan, anchor, context):
        key = (context.snapshot.query_snapshot_id, anchor.occurrence_id)
        if key in self._plans and self._plans[key] != plan:
            raise ContractError(ErrorCode.CAS_CONFLICT, 'temporal plan is immutable')
        self._plans[key] = plan
        self._direction_results.setdefault(key, [])

    def bind_step(self, request_id, anchor_id, step, context):
        key = (context.snapshot.query_snapshot_id, anchor_id)
        plan = self._plans[key]
        position = len(self._direction_results[key])
        if position >= len(plan.steps) or plan.steps[position] != step:
            raise ContractError(ErrorCode.INVALID_PHASE_TRANSITION, 'temporal direction order cannot change')
        self._steps[(key, request_id)] = step

    def _search_direction(self, request, context):
        key = (context.snapshot.query_snapshot_id, request.anchor_occurrence_id)
        step = self._steps.get((key, request.request_id))
        plan = self._plans[key]
        if step is None or len(self._direction_results[key]) >= len(plan.steps) or plan.steps[len(self._direction_results[key])] != step:
            raise ContractError(ErrorCode.INVALID_PHASE_TRANSITION, 'orphan or repeated temporal result')
        if step.span is None:
            payload = dict(status='partial', rows=(), coverage_complete=False, gaps=('interval_outside_video',),
                evidence_refs=('temporal:video-boundary',), provenance=('temporal:bounds',))
        elif self._directional_provider is None:
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'directional evidence provider is not configured')
        else:
            payload = _validate_payload(self._directional_provider(step, request, context), frozenset({
                'status', 'rows', 'coverage_complete', 'gaps', 'evidence_refs', 'provenance'}))
        status = require_facade_status(payload['status'])
        complete = _require_coverage_complete(payload)
        rows, gaps = tuple(payload['rows']), list(payload['gaps'])
        refs = tuple(payload['evidence_refs'])
        if status not in (ExecutionStatus.SUCCEEDED, ExecutionStatus.PARTIAL):
            rows = ()
            gaps.append(status.value)
        for row in rows:
            if (not isinstance(row, Mapping) or row.get('evidence_ref') not in refs or step.span is None or
                not isinstance(row.get('start_ms'), int) or not isinstance(row.get('end_ms'), int) or
                not step.span.start_ms <= row['start_ms'] < row['end_ms'] <= step.span.end_ms):
                raise ContractError(ErrorCode.OBSERVATION_INVALID, 'directional evidence has invalid source or interval')
        if not complete and not gaps:
            gaps.append('coverage_incomplete')
        complete = status is ExecutionStatus.SUCCEEDED and complete and not gaps
        if not complete and status is ExecutionStatus.SUCCEEDED:
            status = ExecutionStatus.PARTIAL
        result = dict(status=status.value, query_snapshot_id=context.snapshot.query_snapshot_id, scope=context.scope,
            search_direction=step.direction,
            before=rows if step.direction == 'before' else (),
            target=rows if step.direction == 'target' else (),
            after=rows if step.direction == 'after' else (),
            coverage={'complete': complete, 'gaps': tuple(gaps)},
            provenance=tuple(payload['provenance']), source_refs=refs or ('temporal:empty',))
        if status not in (ExecutionStatus.SUCCEEDED, ExecutionStatus.PARTIAL):
            from xihevideo_causal_qa.tools.causal.contracts import _technical_error
            result['technical_error'] = _technical_error(status, gaps[0])
        self._direction_results[key].append(result)
        return result

    def retrieve_causal_evidence(
        self,
        request: CausalEvidenceRequest,
        context: TrustedQueryContext,
    ) -> CausalEvidencePacket:
        if "retrieve_causal_evidence" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "causal evidence is not allowed")
        key = (context.snapshot.query_snapshot_id, request.target_occurrence_id)
        if (key, request.request_id) in self._media_bindings:
            return self._media_evidence(request, context, key)
        if key in self._plans:
            results = self._direction_results[key]
            if len(results) != len(self._plans[key].steps):
                raise ContractError(ErrorCode.OBSERVATION_INVALID, 'temporal search is incomplete')
            gaps = tuple(dict.fromkeys(gap for item in results for gap in item['coverage']['gaps']))
            complete = all(item['coverage']['complete'] for item in results)
            return CausalEvidencePacket(request.target_occurrence_id, context.snapshot.query_snapshot_id, context.scope,
                ExecutionStatus.SUCCEEDED if complete else ExecutionStatus.PARTIAL,
                *(tuple(row for item in results for row in item[direction]) for direction in ('before', 'target', 'after')),
                complete, gaps, tuple(dict.fromkeys(ref for item in results for ref in item['source_refs'])), ('evidence:directional-v1',))
        payload = _validate_payload(self._causal_provider(request, context), _CAUSAL_FIELDS)
        provider_coverage_complete = _require_coverage_complete(payload)
        before = tuple(payload["before"])
        target = tuple(payload["target"])
        after = tuple(payload["after"])
        gaps = list(payload["gaps"])
        if not before and "before_missing" not in gaps:
            gaps.append("before_missing")
        if not target and "target_missing" not in gaps:
            gaps.append("target_missing")
        if not after and "after_missing" not in gaps:
            gaps.append("after_missing")
        status = require_facade_status(payload["status"])
        if status is not ExecutionStatus.SUCCEEDED and not gaps:
            gaps.append(f"provider_status:{status.value}")
        gaps = list(dict.fromkeys(gaps))
        complete = (
            status is ExecutionStatus.SUCCEEDED
            and provider_coverage_complete
            and bool(before and target and after)
            and not gaps
        )
        if not complete and status is ExecutionStatus.SUCCEEDED:
            status = ExecutionStatus.PARTIAL
        return CausalEvidencePacket(
            target_occurrence_id=request.target_occurrence_id,
            query_snapshot_id=context.snapshot.query_snapshot_id,
            scope=context.scope,
            status=status,
            before=before,
            target=target,
            after=after,
            coverage_complete=complete,
            gaps=tuple(gaps),
            evidence_refs=tuple(payload["evidence_refs"]),
            provenance=tuple(dict.fromkeys(("evidence_facade:v1", *tuple(payload["provenance"])))),
        )

    def search_temporal_evidence(
        self,
        request: TemporalEvidenceRequest,
        context: TrustedQueryContext,
    ) -> TemporalEvidenceResult:
        if "search_temporal_evidence" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "temporal evidence is not allowed")
        if (context.snapshot.query_snapshot_id, request.anchor_occurrence_id) in self._plans:
            return self._search_direction(request, context)
        payload = _validate_payload(self._temporal_provider(request, context), _TEMPORAL_FIELDS)
        provider_coverage_complete = _require_coverage_complete(payload)
        status = require_facade_status(payload["status"])
        gaps = list(payload["gaps"])
        if status is not ExecutionStatus.SUCCEEDED and not gaps:
            gaps.append(f"provider_status:{status.value}")
        if not provider_coverage_complete and not gaps:
            gaps.append("coverage_incomplete")
        gaps = list(dict.fromkeys(gaps))
        coverage_complete = (
            status is ExecutionStatus.SUCCEEDED
            and provider_coverage_complete
            and not gaps
        )
        if not coverage_complete and status is ExecutionStatus.SUCCEEDED:
            status = ExecutionStatus.PARTIAL
        return TemporalEvidenceResult(
            anchor_occurrence_id=request.anchor_occurrence_id,
            query_snapshot_id=context.snapshot.query_snapshot_id,
            scope=context.scope,
            status=status,
            before=tuple(payload["before"]),
            after=tuple(payload["after"]),
            coverage_complete=coverage_complete,
            gaps=tuple(gaps),
            evidence_refs=tuple(payload["evidence_refs"]),
            provenance=tuple(dict.fromkeys(("evidence_facade:v1", *tuple(payload["provenance"])))),
        )

    @staticmethod
    def check_causal_sufficiency(
        packet: CausalEvidencePacket,
        context: TrustedQueryContext,
    ) -> SufficiencyDecision:
        if "check_causal_sufficiency" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "sufficiency check is not allowed")
        validate_revision_scope(context.scope, packet.scope)
        if packet.query_snapshot_id != context.snapshot.query_snapshot_id:
            raise ContractError(ErrorCode.REVISION_MISMATCH, "causal packet belongs to another query snapshot")
        missing: list[str] = []
        if packet.status is not ExecutionStatus.SUCCEEDED:
            missing.append("status_not_succeeded")
        if packet.coverage_complete is not True:
            missing.append("coverage_incomplete")
        missing.extend(
            name
            for name, rows in (
                ("before", packet.before),
                ("target", packet.target),
                ("after", packet.after),
            )
            if not rows
        )
        missing.extend(packet.gaps)
        missing_requirements = tuple(dict.fromkeys(missing))
        sufficient = not missing_requirements
        return SufficiencyDecision(
            query_snapshot_id=packet.query_snapshot_id,
            scope=packet.scope,
            sufficient=sufficient,
            reason_code=(
                "causal_evidence_sufficient"
                if sufficient
                else ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE.value
            ),
            evidence_refs=packet.evidence_refs,
            missing_requirements=missing_requirements,
            provenance=("sufficiency_policy:v1", f"query_snapshot:{packet.query_snapshot_id}"),
        )


def retrieve_causal_evidence(request, context, *, facade: EvidenceFacade):
    return facade.retrieve_causal_evidence(request, context)


def search_temporal_evidence(request, context, *, facade: EvidenceFacade):
    return facade.search_temporal_evidence(request, context)


def check_causal_sufficiency(packet, context, *, facade: EvidenceFacade):
    return facade.check_causal_sufficiency(packet, context)


__all__ = [
    "EvidenceFacade",
    "check_causal_sufficiency",
    "retrieve_causal_evidence",
    "search_temporal_evidence",
]
