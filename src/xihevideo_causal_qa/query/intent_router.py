from __future__ import annotations

from enum import Enum

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class Intent(str, Enum):
    GENERAL = "general"
    CAUSAL = "causal"


class QuestionKind(str, Enum):
    GENERAL = "general"
    CAUSE = "cause"
    RESULT = "result"
    PURPOSE = "purpose"
    IDENTITY = "identity"
    COUNTERFACTUAL = "counterfactual"
    HIDDEN_INTENT = "hidden_intent"


_CAUSAL_QUESTION_KINDS = frozenset(kind for kind in QuestionKind if kind is not QuestionKind.GENERAL)


def route_intent(question_kind: QuestionKind | str) -> Intent:
    try:
        kind = QuestionKind(question_kind)
    except ValueError as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "question kind is not recognized by the intent router",
            details={"question_kind": question_kind},
        ) from exc
    return Intent.CAUSAL if kind in _CAUSAL_QUESTION_KINDS else Intent.GENERAL


__all__ = ["Intent", "QuestionKind", "route_intent"]
