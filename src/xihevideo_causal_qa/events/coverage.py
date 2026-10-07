"""Temporal coverage checks shared by occurrence aggregation and publication."""

from xihevideo_causal_qa.events.observation import Coverage
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def covers_span(coverage: Coverage, span: GlobalTimeSpan) -> bool:
    if any(gap.start_ms < span.end_ms and gap.end_ms > span.start_ms for gap in coverage.gap_ranges):
        return False
    cursor = span.start_ms
    for covered in sorted(coverage.ranges, key=lambda item: (item.start_ms, item.end_ms)):
        if covered.end_ms <= cursor:
            continue
        if covered.start_ms > cursor:
            return False
        cursor = max(cursor, covered.end_ms)
        if cursor >= span.end_ms:
            return True
    return False
