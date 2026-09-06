"""Cross-phase immutable contracts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping


SCHEMA_VERSION = "1.0.0"


def to_canonical_data(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_canonical_data(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): to_canonical_data(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [to_canonical_data(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [to_canonical_data(item) for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True))
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        to_canonical_data(value),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_digest(value: Any) -> str:
    payload = canonical_json(value).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): freeze_value(item) for key, item in value.items()}
        )
    if isinstance(value, (tuple, list)):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze_value(item) for item in value)
    return value


def contract_manifest() -> dict[str, dict[str, str]]:
    from xihevideo_causal_qa.runtime.errors import (
        ERROR_SCHEMA_DIGEST,
        ERROR_SCHEMA_VERSION,
    )
    from xihevideo_causal_qa.query.causal.contracts import (
        CAUSAL_SCHEMA_DIGEST,
        CAUSAL_SCHEMA_VERSION,
    )
    from xihevideo_causal_qa.retrieval.contracts import (
        RETRIEVAL_SCHEMA_DIGEST,
        RETRIEVAL_SCHEMA_VERSION,
    )
    from xihevideo_causal_qa.runtime.trace_contracts import (
        TRACE_SCHEMA_DIGEST,
        TRACE_SCHEMA_VERSION,
    )
    from xihevideo_causal_qa.services.index_manifest_contracts import (
        INDEX_SCHEMA_DIGEST,
        INDEX_SCHEMA_VERSION,
    )
    from xihevideo_causal_qa.services.revision_contracts import (
        REVISION_SCHEMA_DIGEST,
        REVISION_SCHEMA_VERSION,
    )
    from xihevideo_causal_qa.storage.artifact_contracts import (
        ARTIFACT_SCHEMA_DIGEST,
        ARTIFACT_SCHEMA_VERSION,
    )
    from xihevideo_causal_qa.tools.causal.invocation_contracts import (
        FACADE_INVOCATION_SCHEMA_DIGEST,
        FACADE_INVOCATION_SCHEMA_VERSION,
    )

    return {
        "artifact": {
            "version": ARTIFACT_SCHEMA_VERSION,
            "digest": ARTIFACT_SCHEMA_DIGEST,
        },
        "causal": {"version": CAUSAL_SCHEMA_VERSION, "digest": CAUSAL_SCHEMA_DIGEST},
        "errors": {"version": ERROR_SCHEMA_VERSION, "digest": ERROR_SCHEMA_DIGEST},
        "facade_invocation": {
            "version": FACADE_INVOCATION_SCHEMA_VERSION,
            "digest": FACADE_INVOCATION_SCHEMA_DIGEST,
        },
        "index": {"version": INDEX_SCHEMA_VERSION, "digest": INDEX_SCHEMA_DIGEST},
        "retrieval": {
            "version": RETRIEVAL_SCHEMA_VERSION,
            "digest": RETRIEVAL_SCHEMA_DIGEST,
        },
        "revision": {
            "version": REVISION_SCHEMA_VERSION,
            "digest": REVISION_SCHEMA_DIGEST,
        },
        "trace": {"version": TRACE_SCHEMA_VERSION, "digest": TRACE_SCHEMA_DIGEST},
    }


def __getattr__(name: str) -> object:
    if name in {"Phase0AuthorityRoot", "create_phase0_authority_root"}:
        from xihevideo_causal_qa.contracts.authority_root import (
            Phase0AuthorityRoot,
            create_phase0_authority_root,
        )

        return {
            "Phase0AuthorityRoot": Phase0AuthorityRoot,
            "create_phase0_authority_root": create_phase0_authority_root,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SCHEMA_VERSION",
    "Phase0AuthorityRoot",
    "canonical_json",
    "contract_manifest",
    "freeze_value",
    "sha256_digest",
    "to_canonical_data",
    "create_phase0_authority_root",
]
