from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for import_root in (ROOT, SRC):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from tests.fixtures.phase0_contract_fixtures import fixture_digests
from xihevideo_causal_qa.contracts import contract_manifest
from xihevideo_causal_qa.contracts.baseline_report import (
    build_phase0_baseline_report,
    validate_phase0_checkout,
)
from xihevideo_causal_qa.services.migrations import discover_migrations


ARCHIVE_VERIFICATION_TEST = (
    "tests/contract/test_phase0_compatibility.py::"
    "test_machine_readable_phase0_report_archives_versions_and_digests"
)
DEFAULT_COMMAND = (
    "uv run pytest tests/media tests/causal tests/retrieval "
    "tests/indexing tests/runtime tests/storage tests/contract "
    f"--deselect={ARCHIVE_VERIFICATION_TEST} -q "
    "--junitxml=reports/phase0-pytest-results.xml"
)
DEFAULT_TESTCASE_MANIFEST = ROOT / "tests" / "fixtures" / "phase0-testcases.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Phase 0 baseline report")
    parser.add_argument(
        "--junit",
        type=Path,
        default=ROOT / "reports" / "phase0-pytest-results.xml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "phase0-contract-baseline.json",
    )
    parser.add_argument("--command", default=DEFAULT_COMMAND)
    parser.add_argument(
        "--testcase-manifest",
        type=Path,
        default=DEFAULT_TESTCASE_MANIFEST,
    )
    parser.add_argument("--tested-commit")
    parser.add_argument("--verified-on", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    tested_commit = args.tested_commit or subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    checkout_audit = validate_phase0_checkout(
        root=ROOT,
        tested_commit=tested_commit,
        allowed_dirty_paths=(args.junit, args.output),
    )

    report = build_phase0_baseline_report(
        root=ROOT,
        junit_path=args.junit,
        command=args.command,
        expected_command=DEFAULT_COMMAND,
        testcase_manifest_path=args.testcase_manifest,
        tested_commit=tested_commit,
        verified_on=args.verified_on,
        contracts=contract_manifest(),
        fixture_hashes=fixture_digests(),
        migrations=discover_migrations(),
        checkout_audit=checkout_audit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
