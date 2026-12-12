from __future__ import annotations

from enum import Enum
import re

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class Intent(str, Enum):
    GENERAL = "general"
    CAUSAL = "causal"


class QuestionKind(str, Enum):
    GENERAL = "general"
    TEMPORAL_LOCALIZATION = "temporal_localization"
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


def classify_question_kind(snapshot_or_text) -> QuestionKind:
    text = getattr(snapshot_or_text, "original_user_query_text", snapshot_or_text)
    if not isinstance(text, str) or not text.strip():
        raise ContractError(ErrorCode.CONTRACT_INVALID, "question text is required")
    # Specific intent wins over broad 'why' expressions. Rewrites never route.
    patterns = (
        (QuestionKind.COUNTERFACTUAL, r"\bwhat if\b|\bwould .* if\b|\bhad not\b|如果|假如|要是"),
        (QuestionKind.HIDDEN_INTENT, r"hidden inten|secretly|really thinking|隐藏意图|真实意图|心里在想"),
        (QuestionKind.PURPOSE, r"\bpurpose\b|\bgoal\b|\bin order to\b|为了|目的|意图"),
        (QuestionKind.RESULT, r"\bas a result\b|\bconsequence|\boutcome\b|what happened (after|next)|结果|后果|导致了什么"),
        (QuestionKind.IDENTITY, r"\bwho\b|\bwhose\b|\bwhich (person|vehicle|object)\b|是谁|哪个人|哪辆"),
        (QuestionKind.TEMPORAL_LOCALIZATION, r"\bwhen\b|\bwhat time\b|\bwhere in the video\b|什么时候|何时|几秒|时间段"),
        (QuestionKind.CAUSE, r"\bwhy\b|\bwhat caused\b|\breason\b|为什么|为何|原因"),
    )
    return next((kind for kind, pattern in patterns if re.search(pattern, text, re.I)), QuestionKind.GENERAL)


def asks_first_occurrence(snapshot_or_text) -> bool:
    text = getattr(snapshot_or_text, 'original_user_query_text', snapshot_or_text)
    return (classify_question_kind(text) is QuestionKind.TEMPORAL_LOCALIZATION and
            bool(re.search(r'\bfirst\b|\bearliest\b|\u7b2c\u4e00\u6b21|\u7b2c\u4e00\u4e2a|\u9996\u6b21|\u6700\u65e9', text, re.I)))


__all__ = ["Intent", "QuestionKind", "route_intent", "classify_question_kind"]
