from dataclasses import replace
from datetime import datetime, timezone, timedelta

import pytest

from xihevideo_causal_qa.rollout.metrics import MetricSample, OBSERVABLE_METRICS, compute_rollout_metrics
from xihevideo_causal_qa.rollout.gates import GatePolicy, check_release_gates

NOW = datetime(2026, 10, 7, tzinfo=timezone.utc)
LABELS = {"tenant_id": "t1", "video_id": "v1", "revision_id": "r1", "policy_version": "p1"}


def healthy_metrics():
    policy = GatePolicy()
    values = {name: (limit if direction == "minimum" else 0.0)
              for name, (direction, limit) in policy.thresholds.items()}
    values.update({name: 0.0 for name in OBSERVABLE_METRICS - values.keys()})
    return compute_rollout_metrics(tuple(MetricSample(name, value, LABELS, NOW - timedelta(milliseconds=1))
                                        for name, value in values.items()),
                                  LABELS, NOW - timedelta(seconds=1), NOW)


def test_all_required_metrics_and_fresh_window_needed():
    metrics = healthy_metrics()
    assert check_release_gates(metrics, now=NOW).action == "pass"
    missing = replace(metrics, values={}, counts={})
    assert check_release_gates(missing, now=NOW).action == "pause"
    assert check_release_gates(metrics, now=NOW + timedelta(hours=1)).action == "pause"


def test_regression_and_provenance_break_require_rollback():
    metrics = healthy_metrics()
    values = dict(metrics.values, claim_provenance_rate=0.9)
    assert check_release_gates(replace(metrics, values=values), now=NOW).action == "rollback"
    values = dict(metrics.values, technical_failure_rate=0.02)
    assert check_release_gates(replace(metrics, values=values), baseline=metrics, now=NOW).action == "rollback"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_nonfinite_or_negative_metrics_are_rejected(value):
    with pytest.raises(ValueError):
        MetricSample("pts_error_ms", value, LABELS, NOW)


def test_high_cardinality_member_labels_are_rejected():
    with pytest.raises(ValueError):
        MetricSample("pts_error_ms", 0, dict(LABELS, observation_id="obs-1"), NOW)


def test_coverage_uses_worst_value_and_filters_scope():
    samples = (MetricSample("before_coverage", 1, LABELS, NOW),
               MetricSample("before_coverage", 0.4, LABELS, NOW),
               MetricSample("before_coverage", 0, dict(LABELS, tenant_id="other"), NOW))
    metrics = compute_rollout_metrics(samples, LABELS, NOW, NOW + timedelta(seconds=1))
    assert metrics.values["before_coverage"] == 0.4


@pytest.mark.parametrize("name", sorted(OBSERVABLE_METRICS))
def test_each_required_metric_must_be_observed(name):
    metrics = healthy_metrics()
    values, counts = dict(metrics.values), dict(metrics.counts)
    values.pop(name)
    counts.pop(name)
    report = check_release_gates(replace(metrics, values=values, counts=counts), now=NOW)
    assert report.action != "pass"
    assert "missing_metric:" + name in report.reasons


@pytest.mark.parametrize("count", [float("nan"), float("inf"), True, -1, 1.5])
def test_aggregate_sample_counts_must_be_nonnegative_integers(count):
    metrics = healthy_metrics()
    with pytest.raises(ValueError):
        replace(metrics, counts=dict(metrics.counts, pts_error_ms=count))


@pytest.mark.parametrize("changes", [
    {"values": {"request-id-123": 0}, "counts": {"request-id-123": 1}},
    {"values": {"before_coverage": True}, "counts": {"before_coverage": 1}},
    {"values": {"before_coverage": 2.0}, "counts": {"before_coverage": 1}},
    {"scope": dict(LABELS, policy_version=" ")},
])
def test_aggregate_metrics_cannot_bypass_sample_validation(changes):
    with pytest.raises(ValueError):
        replace(healthy_metrics(), **changes)


@pytest.mark.parametrize("changes", [
    {"minimum_samples": float("nan")}, {"minimum_samples": True},
    {"max_age_seconds": float("nan")}, {"max_age_seconds": float("inf")},
    {"allowed_failure_increase": float("nan")}, {"allowed_failure_increase": -1},
])
def test_invalid_policy_cannot_disable_gates(changes):
    with pytest.raises(ValueError):
        GatePolicy(**changes)


def test_provenance_gate_cannot_be_relaxed_or_reversed():
    for threshold in (("minimum", 0), ("maximum", 1)):
        with pytest.raises(ValueError):
            GatePolicy(thresholds=dict(GatePolicy().thresholds, claim_provenance_rate=threshold))


def test_unfinished_metric_window_cannot_pass():
    metrics = replace(healthy_metrics(), window_end=NOW + timedelta(days=1))
    assert check_release_gates(metrics, now=NOW).action == "pause"


def test_sufficiency_pass_rate_keeps_worst_observed_value():
    samples = tuple(MetricSample("sufficiency_pass_rate", v, LABELS, NOW) for v in (0.2, 1.0))
    metrics = compute_rollout_metrics(samples, LABELS, NOW, NOW + timedelta(seconds=1))
    assert metrics.values["sufficiency_pass_rate"] == 0.2


@pytest.mark.parametrize("name", ["verification_pass_rate", "fallback_rate", "before_coverage"])
def test_sample_rates_cannot_exceed_one(name):
    with pytest.raises(ValueError):
        MetricSample(name, 1.01, LABELS, NOW)


def test_unobserved_baseline_cannot_hide_technical_failure_regression():
    metrics = healthy_metrics()
    baseline = replace(metrics, counts=dict(metrics.counts, technical_failure_rate=0))
    assert check_release_gates(metrics, baseline=baseline, now=NOW).action == "pause"


@pytest.mark.parametrize("name", sorted(GatePolicy().thresholds))
def test_each_gate_accepts_boundary_and_rolls_back_on_regression(name):
    metrics = healthy_metrics()
    direction, limit = GatePolicy().thresholds[name]
    boundary = replace(metrics, values=dict(metrics.values, **{name: limit}))
    assert check_release_gates(boundary, now=NOW).action == "pass"
    regression = limit - 0.01 if direction == "minimum" else limit + 0.01
    failed = replace(metrics, values=dict(metrics.values, **{name: regression}))
    assert check_release_gates(failed, now=NOW).action == "rollback"
