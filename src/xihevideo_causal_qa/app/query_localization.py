"""Bounded localization batches that retain independently valid siblings."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from time import monotonic

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.tools.causal.contracts import ProviderGap
from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade

from .model_request_context import annotate_model_validation, guard_model_request, model_request_scope
from .providers import ProviderError


LOCALIZATION_INSTRUCTIONS = (
    'Find stored observations matching the event actually asked about. For a general video summary '
    'select representative visible events. Schema: {"matches": [{"evidence_id": string, '
    '"score": number 0..1, "subject": string}]}. Subject is a visible entity identifier or label. '
    'For why/when questions localize the target event, not merely a potential cause. '
    'For first/earliest occurrence questions return ALL matching observations in this batch; '
    'the code orders their source timestamps. A higher score at a later time does not make it first. '
    'Do not choose unrelated events. Return an empty matches list when no observation matches.'
)


@dataclass(frozen=True, slots=True)
class LocalizationBatch:
    rows: tuple[dict, ...]
    matches: tuple[dict, ...]
    gap: str | None = None


def _matches(value, batch):
    if (not isinstance(value, dict) or set(value) != {'matches'}
            or not isinstance(value['matches'], list) or len(value['matches']) > len(batch)):
        raise ContractError(ErrorCode.OBSERVATION_INVALID, 'invalid localization matches')
    allowed = {row['id'] for row in batch}
    seen, validated = set(), []
    for match in value['matches']:
        if not isinstance(match, dict) or set(match) != {'evidence_id', 'score', 'subject'}:
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'invalid localization match')
        evidence_id, score, subject = match['evidence_id'], match['score'], match['subject']
        if (not isinstance(evidence_id, str) or evidence_id not in allowed or evidence_id in seen
                or type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1
                or not isinstance(subject, str) or not subject.strip()):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'localization selected an invalid source')
        seen.add(evidence_id)
        validated.append(dict(match))
    return tuple(validated)


def iter_localization_batches(rows, *, models, question, structured, cancellation, batch_size=32,
                              stage_timeout_seconds=45.0):
    """Yield only fully validated batches; failed siblings become explicit gaps.

    The caller owns lineage validation, score filtering, and promotion to trusted
    observations. No retry, DB access, early-match truncation or parallel I/O is
    performed here. A short stage budget only limits this fallback; expiration
    of the outer query budget or cancellation still aborts the query.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError('Invalid localization batch size')
    if (type(stage_timeout_seconds) not in (int, float) or not math.isfinite(stage_timeout_seconds)
            or not 0 < stage_timeout_seconds <= 900):
        raise ValueError('Invalid localization stage timeout')
    rows = tuple(rows)
    stage_end = monotonic() + stage_timeout_seconds
    deadline = datetime.now(timezone.utc) + timedelta(seconds=stage_timeout_seconds)
    for offset in range(0, len(rows), batch_size):
        cancellation.guard_new_work()
        guard_model_request()
        batch = rows[offset:offset + batch_size]
        if monotonic() >= stage_end:
            yield LocalizationBatch(batch, (), 'stage_deadline')
            return
        matches, gap, value = (), None, None
        try:
            # Exit this context before yielding, so consumers keep their own
            # scope even when they stop consuming or interleave other work.
            with model_request_scope(deadline=deadline):
                guard_model_request()
                value = structured(models, dict(task='localize', question=question, evidence=list(batch)),
                                   LOCALIZATION_INSTRUCTIONS)
                cancellation.guard_new_work()
                guard_model_request()
                matches = _matches(value, batch)
                guard_model_request()
        except ProviderError as error:
            if error.code == 'cancelled':
                raise
            gap = 'observation_invalid' if error.code == 'invalid_response' else 'provider_unavailable'
        except ContractError as error:
            if error.code not in {ErrorCode.OBSERVATION_INVALID, ErrorCode.PROVIDER_UNAVAILABLE}:
                raise
            if error.code is ErrorCode.OBSERVATION_INVALID:
                annotate_model_validation(value)
            gap = error.code.value
        cancellation.guard_new_work()
        guard_model_request()
        if monotonic() >= stage_end:
            yield LocalizationBatch(batch, (), 'stage_deadline')
            return
        yield LocalizationBatch(batch, matches, gap)


class ApplicationLocalizationFacade(LocalizationFacade):
    """Add batch coverage gaps without invalidating a valid sibling's receipt."""

    def __init__(self, adapters, *, providers):
        super().__init__(adapters)
        self.providers = providers

    def locate_video_candidates(self, request, context):
        self.providers.cancellation.guard_new_work()
        guard_model_request()
        result = super().locate_video_candidates(request, context)
        self.providers.cancellation.guard_new_work()
        guard_model_request()
        codes = []
        for gap in getattr(self.providers, 'localization_gaps', ()):
            if gap == 'stage_deadline':
                codes.extend(('timeout', 'stage_deadline'))
            elif gap in {'provider_unavailable', 'observation_invalid'}:
                codes.append(gap)
        if not codes:
            return result
        provider_id = next((adapter.provider_id for adapter in self._adapters
                            if adapter.locator_role == 'action'), 'application:descriptions:v1')
        additions = tuple(ProviderGap(provider_id, 'action', code, code in {'provider_unavailable', 'timeout'})
                          for code in dict.fromkeys(codes))
        # Put the actual technical cause before the facade's no-observations
        # marker so an all-failed response cannot appear to be a semantic miss.
        gaps = tuple(dict.fromkeys((*additions, *result.gaps)))
        status = ExecutionStatus.PARTIAL if result.localization_observations else result.status
        return replace(result, status=status, gaps=gaps)
