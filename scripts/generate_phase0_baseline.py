from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fixtures.phase0_contract_fixtures import fixture_digests
from xihevideo_causal_qa.contracts import contract_manifest
from xihevideo_causal_qa.contracts.baseline_report import build_phase0_baseline_report
from xihevideo_causal_qa.services.migrations import discover_migrations


DEFAULT_COMMAND = (
    "uv run pytest tests/media tests/causal tests/retrieval "
    "tests/indexing tests/runtime tests/storage tests/contract -q "
    "--junitxml=reports/phase0-pytest-results.xml"
)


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
    parser.add_argument("--verified-on", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()

    report = build_phase0_baseline_report(
        root=ROOT,
        junit_path=args.junit,
        command=args.command,
        verified_on=args.verified_on,
        contracts=contract_manifest(),
        fixture_hashes=fixture_digests(),
        migrations=discover_migrations(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
