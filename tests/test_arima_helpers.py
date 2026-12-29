"""Check both sides of each sample-size cutoff without fitting a model."""

import pytest

from src.core.arima_its import _infer_seasonal_period


@pytest.mark.parametrize(
    ("n", "expected_period"),
    [
        (0, 0),
        (1, 0),
        (50, 0),
        (51, 4),
        (200, 4),
        (201, 12),
        (3000, 12),
        (3001, 7),
        (10000, 7),
        (10001, 0),
        (50000, 0),
    ],
)
def test_infer_seasonal_period(n: int, expected_period: int) -> None:
    assert _infer_seasonal_period(n) == expected_period
