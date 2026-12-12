"""Source-clock regressions. These fixtures do not load model weights."""
from fractions import Fraction

from export_video_observations import SampleClock, append_coverage


def test_sampling_keeps_original_times_across_nonzero_start_and_gap():
    clock = SampleClock(5)
    stamps = [90000, 99000, 108090, 126000, 180000]
    assert [clock.tick(pts, Fraction(1, 90000)) for pts in stamps] == [0, None, 1, 2, 5]


def test_coverage_never_bridges_failed_inference_or_tracking_reset():
    intervals = []
    append_coverage(intervals, 11, False)
    append_coverage(intervals, 12, False)
    append_coverage(intervals, 16, True)
    assert intervals == [[11, 12], [16, 16]]
