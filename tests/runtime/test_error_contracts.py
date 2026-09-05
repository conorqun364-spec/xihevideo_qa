from __future__ import annotations

from xihevideo_causal_qa.runtime.errors import (
    ERROR_SCHEMA_DIGEST,
    ERROR_SCHEMA_VERSION,
    ErrorCode,
)


def test_batch_two_error_codes_are_frozen_before_parallel_work() -> None:
    required = {
        "cleanup_failed",
        "definition_invalid",
        "duplicate_terminal",
        "mapping_invalid",
        "media_invalid",
        "probe_failed",
        "replay_incomplete",
        "resource_release_incomplete",
        "revision_not_ready",
    }

    assert required.issubset({code.value for code in ErrorCode})
    assert ERROR_SCHEMA_VERSION == "1.1.0"
    assert ERROR_SCHEMA_DIGEST.startswith("sha256:")
