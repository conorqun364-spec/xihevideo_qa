from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from xihevideo_causal_qa.contracts.baseline_report import (
    build_phase0_baseline_report,
    parse_pytest_junit,
    validate_phase0_checkout,
)


ROOT = Path(__file__).resolve().parents[2]


def test_frozen_command_excludes_post_generation_archive_verification() -> None:
    from scripts.generate_phase0_baseline import (
        DEFAULT_COMMAND,
        DEFAULT_TESTCASE_MANIFEST,
    )

    archive_test = (
        "tests/contract/test_phase0_compatibility.py::"
        "test_machine_readable_phase0_report_archives_versions_and_digests"
    )

    assert f"--deselect={archive_test}" in DEFAULT_COMMAND
    assert archive_test not in DEFAULT_TESTCASE_MANIFEST.read_text(encoding="utf-8")


def write_suite(
    path: Path,
    testcases: tuple[tuple[str, str, str], ...],
    *,
    declared_tests: int | None = None,
) -> None:
    body = "".join(
        f'<testcase classname="{classname}" name="{name}">{child}</testcase>'
        for classname, name, child in testcases
    )
    total = len(testcases) if declared_tests is None else declared_tests
    skipped = sum("<skipped" in child for _, _, child in testcases)
    path.write_text(
        f'<testsuites tests="{total}" failures="0" errors="0" skipped="{skipped}">'
        f'<testsuite name="phase0" tests="{total}" failures="0" errors="0" skipped="{skipped}">'
        f"{body}</testsuite></testsuites>",
        encoding="utf-8",
    )


def test_parse_pytest_junit_aggregates_nested_suites(tmp_path: Path) -> None:
    artifact = tmp_path / "pytest.xml"
    artifact.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<testsuites tests="5" failures="1" errors="1" skipped="1">
  <testsuite name="a" tests="2" failures="0" errors="0" skipped="0" />
  <testsuite name="b" tests="3" failures="1" errors="1" skipped="1" />
</testsuites>
""",
        encoding="utf-8",
    )

    summary = parse_pytest_junit(artifact)

    assert summary == {
        "passed": 2,
        "failed": 1,
        "errors": 1,
        "skipped": 1,
        "exit_code": 1,
    }


def test_build_phase0_report_binds_verification_artifact(tmp_path: Path) -> None:
    root = tmp_path
    reports = root / "reports"
    reports.mkdir()
    artifact = reports / "phase0-pytest-results.xml"
    write_suite(
        artifact,
        (
            ("tests.contract.test_one", "test_a", ""),
            ("tests.contract.test_one", "test_b", ""),
            ("tests.contract.test_two", "test_c", ""),
        ),
    )
    manifest = root / "phase0-testcases.txt"
    manifest.write_text(
        "tests/contract/test_one.py::test_a\n"
        "tests/contract/test_one.py::test_b\n"
        "tests/contract/test_two.py::test_c\n",
        encoding="utf-8",
    )
    command = "uv run pytest phase0 --junitxml=reports/phase0-pytest-results.xml"

    report = build_phase0_baseline_report(
        root=root,
        junit_path=artifact,
        command=command,
        expected_command=command,
        testcase_manifest_path=manifest,
        tested_commit="a" * 40,
        verified_on=date(2026, 9, 5),
        contracts={"causal": {"version": "1.1.0", "digest": "sha256:causal"}},
        fixture_hashes={"happy_path": "sha256:fixture"},
        migrations=(),
    )

    assert report["schema_version"] == "2.0.0"
    assert report["verification"]["artifact"] == "reports/phase0-pytest-results.xml"
    assert report["verification"]["artifact_sha256"].startswith("sha256:")
    assert report["verification"]["passed"] == 3
    assert report["verification"]["exit_code"] == 0
    assert report["verification"]["tested_commit"] == "a" * 40
    assert report["verification"]["testcase_count"] == 3
    assert report["verification"]["testcase_manifest_sha256"].startswith("sha256:")


def test_phase0_report_rejects_zero_skipped_partial_or_wrong_suite(tmp_path: Path) -> None:
    root = tmp_path
    reports = root / "reports"
    reports.mkdir()
    artifact = reports / "phase0.xml"
    manifest = root / "phase0-testcases.txt"
    manifest.write_text("tests/contract/test_one.py::test_a\n", encoding="utf-8")
    common = {
        "root": root,
        "junit_path": artifact,
        "command": "expected-command",
        "expected_command": "expected-command",
        "testcase_manifest_path": manifest,
        "tested_commit": "a" * 40,
        "verified_on": date(2026, 9, 5),
        "contracts": {},
        "fixture_hashes": {},
        "migrations": (),
    }

    write_suite(artifact, ())
    try:
        build_phase0_baseline_report(**common)
    except ValueError:
        pass
    else:
        raise AssertionError("zero-test baseline was accepted")

    write_suite(artifact, (("tests.contract.test_one", "test_a", "<skipped />"),))
    try:
        build_phase0_baseline_report(**common)
    except ValueError:
        pass
    else:
        raise AssertionError("skipped baseline was accepted")

    write_suite(artifact, (("tests.contract.test_other", "test_b", ""),))
    try:
        build_phase0_baseline_report(**common)
    except ValueError:
        pass
    else:
        raise AssertionError("partial or unexpected suite was accepted")

    write_suite(artifact, (("tests.contract.test_one", "test_a", ""),))
    try:
        build_phase0_baseline_report(**{**common, "command": "wrong-command"})
    except ValueError:
        pass
    else:
        raise AssertionError("wrong verification command was accepted")

    try:
        build_phase0_baseline_report(**{**common, "tested_commit": "abc123"})
    except ValueError:
        pass
    else:
        raise AssertionError("non-canonical tested commit was accepted")


def test_phase0_report_cli_runs_as_a_direct_script() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(ROOT / "scripts" / "generate_phase0_baseline.py"),
            "--help",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def init_git_repo(root: Path) -> str:
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "phase0@example.invalid"],
        cwd=root,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Phase 0 Test"],
        cwd=root,
        check=True,
    )
    source = root / "tracked.txt"
    source.write_text("baseline\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=root, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_checkout_audit_requires_existing_head_commit_and_clean_sources(
    tmp_path: Path,
) -> None:
    tested_commit = init_git_repo(tmp_path)
    reports = tmp_path / "reports"
    reports.mkdir()
    junit = reports / "phase0.xml"
    output = reports / "phase0.json"
    junit.write_text("generated\n", encoding="utf-8")

    audit = validate_phase0_checkout(
        root=tmp_path,
        tested_commit=tested_commit,
        allowed_dirty_paths=(junit, output),
    )

    assert audit["head_commit"] == tested_commit
    assert audit["allowed_dirty_paths"] == ("reports/phase0.xml",)

    (tmp_path / "tracked.txt").write_text("modified\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected dirty paths"):
        validate_phase0_checkout(
            root=tmp_path,
            tested_commit=tested_commit,
            allowed_dirty_paths=(junit, output),
        )


def test_checkout_audit_rejects_missing_or_non_head_commit(tmp_path: Path) -> None:
    tested_commit = init_git_repo(tmp_path)
    with pytest.raises(ValueError, match="does not exist"):
        validate_phase0_checkout(
            root=tmp_path,
            tested_commit="f" * 40,
            allowed_dirty_paths=(),
        )

    (tmp_path / "tracked.txt").write_text("second\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "second"], cwd=tmp_path, check=True)
    with pytest.raises(ValueError, match="does not equal HEAD"):
        validate_phase0_checkout(
            root=tmp_path,
            tested_commit=tested_commit,
            allowed_dirty_paths=(),
        )


def test_checkout_audit_rejects_allowlisted_source_or_non_report_paths(
    tmp_path: Path,
) -> None:
    tested_commit = init_git_repo(tmp_path)
    source = tmp_path / "tracked.txt"
    source.write_text("modified\n", encoding="utf-8")

    with pytest.raises(ValueError, match="report output paths"):
        validate_phase0_checkout(
            root=tmp_path,
            tested_commit=tested_commit,
            allowed_dirty_paths=(source,),
        )

    invalid_report = tmp_path / "reports" / "phase0.txt"
    invalid_report.parent.mkdir()
    invalid_report.write_text("generated\n", encoding="utf-8")
    with pytest.raises(ValueError, match="report output paths"):
        validate_phase0_checkout(
            root=tmp_path,
            tested_commit=tested_commit,
            allowed_dirty_paths=(invalid_report,),
        )
