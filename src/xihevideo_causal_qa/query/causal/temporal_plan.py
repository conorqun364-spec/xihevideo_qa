from dataclasses import dataclass

from xihevideo_causal_qa.query.intent_router import QuestionKind
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


ORDERS = {
    QuestionKind.CAUSE: ('before', 'target', 'after'),
    QuestionKind.PURPOSE: ('target', 'after', 'before'),
    QuestionKind.RESULT: ('after', 'target', 'before'),
    QuestionKind.IDENTITY: ('target', 'after', 'before'),
    QuestionKind.COUNTERFACTUAL: ('target', 'before', 'after'),
    QuestionKind.HIDDEN_INTENT: ('target', 'before', 'after'),
    QuestionKind.TEMPORAL_LOCALIZATION: ('target',),
}


@dataclass(frozen=True, slots=True)
class TemporalStep:
    direction: str
    span: GlobalTimeSpan | None
    round_no: int = 1


@dataclass(frozen=True, slots=True)
class TemporalSearchPlan:
    question_kind: QuestionKind
    steps: tuple[TemporalStep, ...]
    media_allowed: bool


def build_temporal_plan(question_kind, anchor, search_span, window_ms=10000):
    kind = QuestionKind(question_kind)
    span = getattr(anchor, 'span', anchor)
    if kind not in ORDERS or window_ms <= 0 or not (
        search_span.start_ms <= span.start_ms < span.end_ms <= search_span.end_ms
    ):
        raise ContractError(ErrorCode.CONTRACT_INVALID, 'invalid causal temporal plan')
    bounds = {
        'before': (max(search_span.start_ms, span.start_ms - window_ms), span.start_ms),
        'target': (span.start_ms, span.end_ms),
        'after': (span.end_ms, min(search_span.end_ms, span.end_ms + window_ms)),
    }
    return TemporalSearchPlan(kind, tuple(
        TemporalStep(direction, GlobalTimeSpan(*bounds[direction]) if bounds[direction][0] < bounds[direction][1] else None)
        for direction in ORDERS[kind]
    ), kind is not QuestionKind.HIDDEN_INTENT)
