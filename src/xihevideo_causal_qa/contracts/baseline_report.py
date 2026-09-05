from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree


BASELINE_SCHEMA_VERSION = "1.1.0"


def _count(element: ElementTree.Element, name: str) -> int:
    raw = element.attrib.get(name, "0")
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"JUnit attribute {name!r} must be an integer") from exc


def parse_pytest_junit(path: Path) -> dict[str, int]:
    root = ElementTree.parse(path).getroot()
    if root.tag not in {"testsuite", "testsuites"}:
        raise ValueError("JUnit root must be testsuite or testsuites")

    if "tests" in root.attrib:
        total = _count(root, "tests")
        failed = _count(root, "failures")
        errors = _count(root, "errors")
        skipped = _count(root, "skipped")
    else:
        suites = tuple(root.findall("./testsuite"))
        total = sum(_count(suite, "tests") for suite in suites)
        failed = sum(_count(suite, "failures") for suite in suites)
        errors = sum(_count(suite, "errors") for suite in suites)
        skipped = sum(_count(suite, "skipped") for suite in suites)

    passed = total - failed - errors - skipped
    if min(total, passed, failed, errors, skipped) < 0:
        raise ValueError("JUnit result counts are inconsistent")
    return {
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "exit_code": 0 if failed == 0 and errors == 0 else 1,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def build_phase0_baseline_report(
    *,
    root: Path,
    junit_path: Path,
    command: str,
    verified_on: date,
    contracts: Mapping[str, Mapping[str, str]],
    fixture_hashes: Mapping[str, str],
    migrations: Sequence[Any],
) -> dict[str, Any]:
    resolved_root = root.resolve()
    resolved_artifact = junit_path.resolve()
    artifact_path = resolved_artifact.relative_to(resolved_root).as_posix()
    verification = parse_pytest_junit(resolved_artifact)
    verification.update(
        {
            "command": command,
            "artifact": artifact_path,
            "artifact_sha256": sha256_file(resolved_artifact),
            "verified_on": verified_on.isoformat(),
        }
    )
    migration_rows = [
        {
            "version": migration.version,
            "name": migration.name,
            "checksum": migration.checksum,
        }
        for migration in migrations
    ]
    return {
        "phase": "0",
        "generated_on": verified_on.isoformat(),
        "schema_version": BASELINE_SCHEMA_VERSION,
        "contracts": {name: dict(value) for name, value in contracts.items()},
        "fixture_digests": dict(fixture_hashes),
        "migration_versions": [row["version"] for row in migration_rows],
        "migrations": migration_rows,
        "verification": verification,
        "storage_authorities": {
            "metadata": "postgresql",
            "vectors": "milvus",
            "media_and_evidence": "object_storage",
            "sqlite_role": "local_and_test_adapter_only",
        },
    }


__all__ = [
    "BASELINE_SCHEMA_VERSION",
    "build_phase0_baseline_report",
    "parse_pytest_junit",
    "sha256_file",
]
