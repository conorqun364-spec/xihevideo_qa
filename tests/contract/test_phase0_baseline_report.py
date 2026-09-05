from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

from xihevideo_causal_qa.contracts.baseline_report import (
    build_phase0_baseline_report,
    parse_pytest_junit,
)


ROOT = Path(__file__).resolve().parents[2]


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
    artifact.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<testsuites tests="3" failures="0" errors="0" skipped="0">
  <testsuite name="phase0" tests="3" failures="0" errors="0" skipped="0" />
</testsuites>
""",
        encoding="utf-8",
    )

    report = build_phase0_baseline_report(
        root=root,
        junit_path=artifact,
        command="uv run pytest phase0 --junitxml=reports/phase0-pytest-results.xml",
        verified_on=date(2026, 9, 5),
        contracts={"causal": {"version": "1.1.0", "digest": "sha256:causal"}},
        fixture_hashes={"happy_path": "sha256:fixture"},
        migrations=(),
    )

    assert report["schema_version"] == "1.1.0"
    assert report["verification"]["artifact"] == "reports/phase0-pytest-results.xml"
    assert report["verification"]["artifact_sha256"].startswith("sha256:")
    assert report["verification"]["passed"] == 3
    assert report["verification"]["exit_code"] == 0


def test_phase0_report_cli_runs_as_a_direct_script() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_phase0_baseline.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
