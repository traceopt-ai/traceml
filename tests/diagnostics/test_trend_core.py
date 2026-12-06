import pytest

from traceml_ai.analytics.trends import (
    compute_trend_evidence,
    compute_trend_pct,
)


def test_compute_trend_evidence_detects_rising_series() -> None:
    series = [100.0 + float(i) for i in range(500)]
    evidence = compute_trend_evidence(series)
    assert evidence is not None
    assert evidence.delta_vs_baseline > 0.0
    assert evidence.delta_pct_vs_baseline is not None
    assert evidence.recent_avg > evidence.mid_avg > evidence.baseline_avg


def test_compute_trend_evidence_uses_supplied_window() -> None:
    series = [10.0] * 10_001
    evidence = compute_trend_evidence(series)
    assert evidence is not None
    assert evidence.points_used == len(series)


@pytest.mark.parametrize(
    ("series", "available"),
    [
        ([], False),
        ([100.0] * 9, False),
        ([100.0] * 10, True),
        ([100.0] * 9 + [float("nan"), float("inf")], False),
    ],
)
def test_default_trend_minimum(series, available) -> None:
    assert (compute_trend_evidence(series) is not None) == available


@pytest.mark.parametrize(
    ("count", "earlier", "recent"),
    [(10, 1.5, 9.5), (99, 5.5, 94.5), (100, 5.5, 95.5)],
)
def test_endpoint_averages(count, earlier, recent) -> None:
    evidence = compute_trend_evidence(list(range(1, count + 1)))
    assert evidence is not None
    assert evidence.baseline_avg == earlier
    assert evidence.recent_avg == recent


@pytest.mark.parametrize(
    ("earlier", "recent", "delta", "percentage"),
    [
        (100.0, 110.0, 10.0, 0.1),
        (100.0, 90.0, -10.0, -0.1),
        (100.0, 100.0, 0.0, 0.0),
        (0.0, 1.0, 1.0, None),
    ],
)
def test_endpoint_change(earlier, recent, delta, percentage) -> None:
    series = [earlier] * 90 + [recent] * 10
    evidence = compute_trend_evidence(series)
    assert evidence is not None
    assert evidence.delta_vs_baseline == delta
    result = compute_trend_pct(series)
    if percentage is None:
        assert result is None
    else:
        assert result == pytest.approx(percentage)
