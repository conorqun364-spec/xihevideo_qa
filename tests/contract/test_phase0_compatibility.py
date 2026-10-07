from __future__ import annotations

import hashlib
import json
from pathlib import Path

from xihevideo_causal_qa.contracts import contract_manifest
from xihevideo_causal_qa.query.causal.contracts import validate_phase_transition
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.migrations import discover_migrations

from tests.fixtures.phase0_contract_fixtures import (
    CAUSAL_MISSING_ROLE,
    EMBEDDING_BEFORE_LOCALIZATION,
    HAPPY_PATH,
    MILVUS_PROJECTION_PENDING,
    STALE_REVISION,
    fixture_digests,
)


ROOT = Path(__file__).resolve().parents[2]


def test_phase2_contract_upgrade_preserves_unmodified_phase0_contracts():
    baseline = json.loads((ROOT / "tests" / "fixtures" / "schema_compatibility.json").read_text(encoding="utf-8"))
    current = contract_manifest()
    assert current == {
        **baseline["contracts"],
        "causal": {
            "version": "2.1.0",
            "digest": "sha256:9f06c459a688fc23c3c2a5fd455982ac98b0407da1680d63f2b84ff83972a75b",
        },
    }


def test_compatibility_matrix_matches_frozen_contract_manifest() -> None:
    compatibility = json.loads(
        (ROOT / "tests" / "fixtures" / "schema_compatibility.json").read_text(encoding="utf-8")
    )

    assert compatibility["schema_version"] == "2.0.0"
    report = json.loads((ROOT / "reports" / "phase0-contract-baseline.json").read_text(encoding="utf-8"))
    assert compatibility["contracts"] == report["contracts"]
    assert compatibility["fixture_digests"] == fixture_digests()
    assert compatibility["readable_versions"] == ["2.0.0"]
    assert compatibility["writable_version"] == "2.0.0"
    assert {"artifact", "errors"}.issubset(compatibility["contracts"])
    for contract_name in ("artifact", "causal", "index", "retrieval", "trace"):
        assert compatibility["contracts"][contract_name]["version"] == "2.0.0"


def test_cross_phase_fixture_vocabulary_is_stable() -> None:
    assert HAPPY_PATH["expected_error"] is None
    assert STALE_REVISION["expected_error"] is ErrorCode.REVISION_MISMATCH
    assert MILVUS_PROJECTION_PENDING["expected_error"] is ErrorCode.INDEX_NOT_READY
    assert CAUSAL_MISSING_ROLE["expected_error"] is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE

    decision = validate_phase_transition(
        EMBEDDING_BEFORE_LOCALIZATION["phase"],
        EMBEDDING_BEFORE_LOCALIZATION["action"],
    )
    assert decision.error_code is EMBEDDING_BEFORE_LOCALIZATION["expected_error"]


def test_machine_readable_phase0_report_archives_versions_and_digests() -> None:
    report = json.loads(
        (ROOT / "reports" / "phase0-contract-baseline.json").read_text(encoding="utf-8")
    )

    assert report["phase"] == "0"
    assert report["schema_version"] == "2.0.0"
    baseline = json.loads((ROOT / "tests" / "fixtures" / "schema_compatibility.json").read_text(encoding="utf-8"))
    assert report["contracts"] == baseline["contracts"]
    assert report["migration_versions"] == ["0001"]
    assert report["fixture_digests"] == fixture_digests()
    discovered = discover_migrations()
    archived_count = len(report["migration_versions"])
    archived_migrations = discovered[:archived_count]
    assert [migration.version for migration in archived_migrations] == report[
        "migration_versions"
    ]
    assert report["migrations"] == [
        {
            "version": migration.version,
            "name": migration.name,
            "checksum": migration.checksum,
        }
        for migration in archived_migrations
    ]
    verification = report["verification"]
    assert verification["command"] == (
        "uv run pytest tests/media tests/causal tests/retrieval "
        "tests/indexing tests/runtime tests/storage tests/contract "
        "--deselect=tests/contract/test_phase0_compatibility.py::"
        "test_machine_readable_phase0_report_archives_versions_and_digests -q "
        "--junitxml=reports/phase0-pytest-results.xml"
    )
    assert verification["passed"] > 0
    assert verification["failed"] == 0
    assert verification["errors"] == 0
    assert verification["skipped"] == 0
    assert verification["exit_code"] == 0
    assert verification["verified_on"] == "2026-09-06"

    artifact = ROOT / verification["artifact"]
    assert artifact.is_file()
    assert verification["artifact_sha256"] == (
        "sha256:" + hashlib.sha256(artifact.read_bytes()).hexdigest()
    )
