from __future__ import annotations

import hashlib
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree


BASELINE_SCHEMA_VERSION = "2.0.0"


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


def _pytest_testcase_ids(path: Path) -> tuple[str, ...]:
    root = ElementTree.parse(path).getroot()
    testcases: list[str] = []
    for testcase in root.iter("testcase"):
        classname = testcase.attrib.get("classname", "").strip()
        name = testcase.attrib.get("name", "").strip()
        if not classname or not name:
            raise ValueError("JUnit testcases require classname and name")
        module_path = classname.replace(".", "/") + ".py"
        testcases.append(f"{module_path}::{name}")
    if len(testcases) != len(set(testcases)):
        raise ValueError("JUnit testcase identities must be unique")
    return tuple(testcases)


def _read_testcase_manifest(path: Path) -> tuple[str, ...]:
    testcases = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not testcases or len(testcases) != len(set(testcases)):
        raise ValueError("Phase 0 testcase manifest must be non-empty and unique")
    return testcases


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def validate_phase0_checkout(
    *,
    root: Path,
    tested_commit: str,
    allowed_dirty_paths: Sequence[Path],
) -> dict[str, Any]:
    if not isinstance(tested_commit, str) or re.fullmatch(
        r"[0-9a-f]{40}", tested_commit
    ) is None:
        raise ValueError("Phase 0 checkout audit requires a canonical commit")
    resolved_root = root.resolve()

    commit_check = subprocess.run(
        ["git", "cat-file", "-e", f"{tested_commit}^{{commit}}"],
        cwd=resolved_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if commit_check.returncode != 0:
        raise ValueError("Phase 0 tested commit does not exist in this repository")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=resolved_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if head != tested_commit:
        raise ValueError("Phase 0 tested commit does not equal HEAD")

    allowed: set[str] = set()
    for path in allowed_dirty_paths:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(resolved_root).as_posix()
        except ValueError as exc:
            raise ValueError("allowed dirty paths must remain within the repository") from exc
        relative_path = Path(relative)
        if (
            not relative_path.parts
            or relative_path.parts[0] != "reports"
            or relative_path.suffix.lower() not in {".xml", ".json"}
        ):
            raise ValueError(
                "allowed dirty paths must be report output paths under reports/"
            )
        allowed.add(relative)

    tracked = subprocess.run(
        ["git", "diff", "HEAD", "--name-only", "--relative"],
        cwd=resolved_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=resolved_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    dirty = tuple(sorted({path.strip().replace("\\", "/") for path in (*tracked, *untracked) if path.strip()}))
    unexpected = tuple(path for path in dirty if path not in allowed)
    if unexpected:
        raise ValueError(
            "Phase 0 checkout has unexpected dirty paths: " + ", ".join(unexpected)
        )
    return {
        "head_commit": head,
        "dirty_paths": dirty,
        "allowed_dirty_paths": tuple(path for path in dirty if path in allowed),
    }


def build_phase0_baseline_report(
    *,
    root: Path,
    junit_path: Path,
    command: str,
    expected_command: str,
    testcase_manifest_path: Path,
    tested_commit: str,
    verified_on: date,
    contracts: Mapping[str, Mapping[str, str]],
    fixture_hashes: Mapping[str, str],
    migrations: Sequence[Any],
    checkout_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if command != expected_command:
        raise ValueError("Phase 0 verification command does not match the frozen command")
    if not isinstance(tested_commit, str) or re.fullmatch(
        r"[0-9a-f]{40}", tested_commit
    ) is None:
        raise ValueError("Phase 0 baseline requires a canonical 40-character commit")
    resolved_root = root.resolve()
    resolved_artifact = junit_path.resolve()
    resolved_manifest = testcase_manifest_path.resolve()
    artifact_path = resolved_artifact.relative_to(resolved_root).as_posix()
    manifest_path = resolved_manifest.relative_to(resolved_root).as_posix()
    verification = parse_pytest_junit(resolved_artifact)
    total = sum(
        verification[name]
        for name in ("passed", "failed", "errors", "skipped")
    )
    if total <= 0:
        raise ValueError("Phase 0 baseline cannot be generated from an empty suite")
    if any(verification[name] for name in ("failed", "errors", "skipped")):
        raise ValueError("Phase 0 baseline requires every frozen testcase to pass")
    expected_testcases = _read_testcase_manifest(resolved_manifest)
    actual_testcases = _pytest_testcase_ids(resolved_artifact)
    if len(actual_testcases) != total:
        raise ValueError("JUnit aggregate count does not match testcase records")
    if actual_testcases != expected_testcases:
        raise ValueError("JUnit testcase list does not match the frozen Phase 0 suite")
    verification.update(
        {
            "command": command,
            "artifact": artifact_path,
            "artifact_sha256": sha256_file(resolved_artifact),
            "verified_on": verified_on.isoformat(),
            "tested_commit": tested_commit,
            "testcase_count": len(expected_testcases),
            "testcase_manifest": manifest_path,
            "testcase_manifest_sha256": sha256_file(resolved_manifest),
        }
    )
    if checkout_audit is not None:
        verification["checkout_audit"] = dict(checkout_audit)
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
    "validate_phase0_checkout",
]
