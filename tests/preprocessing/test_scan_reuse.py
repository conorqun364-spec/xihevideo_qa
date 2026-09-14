from __future__ import annotations

import sqlite3

from xihevideo_causal_qa.preprocessing.scanner import (
    LightweightScanner,
    ScanFrame,
    ScanGap,
    SyntheticScanDecoder,
)
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.storage.preprocessing_repository import (
    PreprocessingRepository,
)
from tests.preprocessing.test_scan_manifest import make_policy, make_revision


def make_repository() -> PreprocessingRepository:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    MigrationRunner().apply(connection)
    return PreprocessingRepository(connection)


def test_same_revision_scan_is_reused_without_second_decoder_pass() -> None:
    repository = make_repository()
    scanner = LightweightScanner(repository)
    decoder = SyntheticScanDecoder(
        duration_ms=2_000,
        frames=tuple(
            ScanFrame(timestamp_ms=value, gray_values=(value // 10,))
            for value in range(0, 2_001, 500)
        ),
    )

    first = scanner.load_or_run_scan(make_revision(), make_policy(), decoder)
    second = scanner.load_or_run_scan(make_revision(), make_policy(), decoder)

    assert decoder.pass_count == 1
    assert second == first
    assert repository.count_scan_manifests() == 1


def test_decoder_gap_creates_partial_manifest_with_exact_gap() -> None:
    decoder = SyntheticScanDecoder(
        duration_ms=3_000,
        frames=(
            ScanFrame(timestamp_ms=0, gray_values=(0,)),
            ScanFrame(timestamp_ms=500, gray_values=(10,)),
            ScanGap(1_000, 2_000, "decoder_timeout"),
            ScanFrame(timestamp_ms=2_500, gray_values=(10,)),
            ScanFrame(timestamp_ms=3_000, gray_values=(10,)),
        ),
    )

    manifest = LightweightScanner(make_repository()).load_or_run_scan(
        make_revision(), make_policy(minimum_scan_samples=2), decoder
    )

    assert manifest.status.value == "partial"
    assert [(gap.start_ms, gap.end_ms) for gap in manifest.gap_ranges] == [
        (1_000, 2_000)
    ]
    assert [(span.start_ms, span.end_ms) for span in manifest.coverage_ranges] == [
        (0, 1_000),
        (2_000, 3_000),
    ]
    assert "decoder_timeout" in manifest.degraded_reasons

