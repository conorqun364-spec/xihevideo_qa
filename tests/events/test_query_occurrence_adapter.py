from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.contracts import create_phase0_authority_root
from xihevideo_causal_qa.events.canonical_event import (
    EventOccurrence as StorageEventOccurrence,
    OccurrenceStaleStatus as StorageStaleStatus,
)
from xihevideo_causal_qa.events.merge_profile import load_merge_profile
from xihevideo_causal_qa.events.occurrence_aggregator import aggregate_occurrences
from xihevideo_causal_qa.events.query_occurrence_adapter import (
    issue_query_occurrence,
    issue_query_occurrences,
)
from xihevideo_causal_qa.query.causal.contracts import (
    EventOccurrence as QueryEventOccurrence,
    OccurrenceFreshness,
    OccurrenceVerificationStatus,
    PolicySnapshot,
    QueryRequest,
    build_query_snapshot,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.events.repository_support import make_verification
from tests.events.occurrence_support import occurrence_observation
from tests.media.test_revision_scope_contract import make_scope


NOW = datetime(2026, 9, 15, 8, 0, tzinfo=timezone.utc)


def make_snapshot() -> object:
    return build_query_snapshot(
        QueryRequest(
            run_id="run-1",
            original_user_query_text="Why did the vehicle stop?",
            optional_query_rewrites=(),
            scope=make_scope(),
            search_span=GlobalTimeSpan(0, 60_000),
            media_fingerprint="sha256:media-1",
            base_index_revision="base-1",
            index_generations=("generation-1",),
            created_at=NOW,
        ),
        PolicySnapshot(
            policy_version="policy-v1",
            retrieval_profile_version="retrieval-v1",
            adaptive_candidate_policy_id="adaptive-v1",
            adaptive_candidate_policy_version="1",
            sufficiency_policy_version="sufficiency-v1",
            main_model_id="model-main",
            main_model_version="1",
            allowed_tools_digest="sha256:tools",
            deadline=datetime(2026, 9, 15, 9, 0, tzinfo=timezone.utc),
            budget={"tool_calls": 12},
        ),
    )


def make_authority(snapshot: object) -> object:
    root = create_phase0_authority_root(
        root_id="phase0-query-adapter-root",
        provenance=("composition-root:v1",),
    )
    return root.create_occurrence_verification_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="occurrence-verifier-1",
        provenance=("verification-controller:v1",),
    )


def make_storage_occurrence() -> StorageEventOccurrence:
    profile = load_merge_profile("continuous", "1.0.0")
    scope = make_scope()
    observations = tuple(
        replace(item, source_checksum=scope.source_checksum)
        for item in (
        occurrence_observation("observation-a", start_ms=10_000, end_ms=10_700),
        occurrence_observation("observation-b", start_ms=10_600, end_ms=11_000),
        )
    )
    cluster = aggregate_occurrences(observations, profile, "cluster-v1").clusters[0]
    return StorageEventOccurrence.from_cluster(cluster, make_verification(cluster))


def test_fresh_storage_occurrence_is_issued_by_query_authority() -> None:
    snapshot = make_snapshot()
    authority = make_authority(snapshot)
    storage_occurrence = make_storage_occurrence()

    assert authority.snapshot == snapshot
    issued = issue_query_occurrence(storage_occurrence, authority)

    assert type(issued) is QueryEventOccurrence
    assert authority.is_issued_occurrence(issued)
    assert issued.verification_status is OccurrenceVerificationStatus.CONFIRMED
    assert issued.stale_status is OccurrenceFreshness.FRESH
    assert issued.span == storage_occurrence.global_span
    assert issued.action_type == storage_occurrence.normalized_action_type
    assert f"phase3c_occurrence:{storage_occurrence.occurrence_id}" in issued.provenance
    assert (
        f"phase3c_occurrence_revision:{storage_occurrence.occurrence_revision_id}"
        in issued.provenance
    )


@pytest.mark.parametrize(
    "stale_status",
    [StorageStaleStatus.STALE, StorageStaleStatus.INVALID],
)
def test_stale_or_invalid_storage_occurrence_cannot_be_issued(
    stale_status: StorageStaleStatus,
) -> None:
    snapshot = make_snapshot()
    authority = make_authority(snapshot)
    storage_occurrence = replace(
        make_storage_occurrence(),
        stale_status=stale_status,
    )

    with pytest.raises(ContractError) as exc_info:
        issue_query_occurrence(storage_occurrence, authority)

    assert exc_info.value.code is ErrorCode.CANDIDATE_UNVERIFIED


def test_scope_mismatch_is_rejected_before_authority_issuance() -> None:
    snapshot = make_snapshot()
    authority = make_authority(snapshot)
    storage_occurrence = replace(
        make_storage_occurrence(),
        source_checksum="sha256:" + "b" * 64,
    )

    with pytest.raises(ContractError) as exc_info:
        issue_query_occurrence(storage_occurrence, authority)

    assert exc_info.value.code is ErrorCode.REVISION_MISMATCH


def test_batch_issuance_deduplicates_revision_ids_and_preserves_order() -> None:
    snapshot = make_snapshot()
    authority = make_authority(snapshot)
    first = make_storage_occurrence()
    second = replace(first, occurrence_id="occurrence-second", occurrence_revision_id="revision-second")

    issued = issue_query_occurrences((second, first, first), authority)

    assert len(issued) == 2
    assert issued[0].provenance.index("phase3c_occurrence:occurrence-second") >= 0
    assert issued[1].provenance.index(f"phase3c_occurrence:{first.occurrence_id}") >= 0
