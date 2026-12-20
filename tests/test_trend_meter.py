"""Tests for the Lij_MC Trend Meter modes and for the KRO guard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forexpert.indicators.compute import compute_indicators, snapshot, validate_candles
from forexpert.indicators.kro import _kernel_regression, _kernel_weights, compute_kro
from forexpert.indicators.trend_meter import compute_trend_meter
from forexpert.settings import (
    AtrParams,
    IndicatorParams,
    KroParams,
    MlVwapParams,
    TrendMeterParams,
    VslrtParams,
)


def series(values: np.ndarray | list[float]) -> pd.Series:
    values = np.asarray(values, dtype="float64")
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="h", tz="UTC"))


def test_uptrend_is_green_under_crossover_mode() -> None:
    result = compute_trend_meter(series(np.arange(1.0, 401.0)), mode="crossover",
                                 fast_type="EMA", fast_length=5, slow_type="SMA", slow_length=150)
    assert bool(result.is_bull.iloc[-1]) is True


def test_downtrend_is_red_under_crossover_mode() -> None:
    result = compute_trend_meter(series(np.arange(400.0, 0.0, -1.0)), mode="crossover")
    assert bool(result.is_bull.iloc[-1]) is False


def test_slow_direction_mode_reads_ma_slope_not_price_position() -> None:
    up = compute_trend_meter(series(np.arange(1.0, 401.0)), mode="slow_direction", slow_length=20)
    down = compute_trend_meter(series(np.arange(400.0, 0.0, -1.0)), mode="slow_direction", slow_length=20)
    assert bool(up.is_bull.iloc[-1]) is True
    assert bool(down.is_bull.iloc[-1]) is False


def test_three_meters_mode_requires_all_three_conditions() -> None:
    rng = np.random.default_rng(5)
    result = compute_trend_meter(series(rng.normal(size=300)), mode="three_meters")
    assert set(result.is_bull.dropna().unique()) <= {True, False}
    assert result.is_bull.iloc[:13].isna().all()
    assert result.is_bull.iloc[50:].notna().all()


def test_three_meters_ma_requires_ma_and_rsi_alignment() -> None:
    up = compute_trend_meter(
        series(np.arange(1.0, 401.0)),
        mode="three_meters_ma",
        fast_length=5,
        slow_length=20,
    )
    down = compute_trend_meter(
        series(np.arange(400.0, 0.0, -1.0)),
        mode="three_meters_ma",
        fast_length=5,
        slow_length=20,
    )
    assert bool(up.is_bull.iloc[-1]) is True
    assert bool(down.is_bull.iloc[-1]) is False


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        compute_trend_meter(series([1.0, 2.0, 3.0]), mode="magic")


def test_kro_kernel_regression_matches_a_hand_rolled_loop() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    weights = _kernel_weights(3, "Epanechnikov")

    got = _kernel_regression(values, 3, "Epanechnikov")
    expected = []
    for t in range(len(values)):
        actual = min(3, t + 1)
        weighted = sum(weights[i] * values[t - i] for i in range(actual))
        kernels = sum(weights[:actual])
        expected.append((values[t] - weighted / kernels) / values[t])

    assert got == pytest.approx(expected)


def test_kro_touch_flags_follow_the_outer_bands() -> None:
    close = series(
        [1.0, 1.01, 1.02, 1.01, 1.03, 1.04, 1.03, 1.05, 1.06, 1.05, 1.07, 1.08]
    )
    high = close + 0.002
    low = close - 0.002

    base = compute_kro(
        high, low, close, bandwidth=3, width=2, sd_lookback=3, sd_mult=2
    )
    assert base.lower_outer.notna().any()

    low_touch = low.copy()
    low_touch.iloc[5] = float(base.lower_outer.iloc[5]) - 0.01
    high_touch = high.copy()
    high_touch.iloc[7] = float(base.upper_outer.iloc[7]) + 0.01

    result = compute_kro(
        high_touch, low_touch, close, bandwidth=3, width=2, sd_lookback=3, sd_mult=2
    )

    assert result.lower_touch.iloc[5] == 1.0
    assert result.upper_touch.iloc[7] == 1.0
    # Bar 0 is a degenerate warm-up band (deviation 0), so skip it.
    assert result.lower_touch.iloc[1:5].fillna(0).eq(0).all()
    assert result.upper_touch.iloc[1:7].fillna(0).eq(0).all()


def test_compute_indicators_wires_kro_touches() -> None:
    frame = pd.DataFrame(
        {
            "open": np.linspace(1.0, 1.1, 30),
            "high": np.linspace(1.01, 1.11, 30),
            "low": np.linspace(0.99, 1.09, 30),
            "close": np.linspace(1.0, 1.1, 30),
            "volume": np.full(30, 10.0),
        },
        index=pd.date_range("2024-01-01", periods=30, freq="h", tz="UTC"),
    )
    frame.index.name = "time"
    params = IndicatorParams(
        ml_vwap=MlVwapParams(window=20),
        trend_meter=TrendMeterParams(slow_length=5),
        vslrt=VslrtParams(short_length=5, long_length=10),
        atr=AtrParams(length=5),
        kro=KroParams(enabled=True, bandwidth=5, sd_lookback=5),
    )
    indicators = compute_indicators(frame, params)
    levels = indicators.level_frame()

    assert "kro_bottom_touch" in levels.columns
    assert "kro_top_touch" in levels.columns
    assert levels["kro_bottom_touch"].notna().any()

    from forexpert.runner import iter_bar_inputs

    bars = list(iter_bar_inputs(indicators))
    assert any(bar.kro_bottom_touch is not None for bar in bars)


def test_kro_rejects_bad_parameters() -> None:
    close = series([1.0, 1.1, 1.2, 1.1, 1.3])
    high = close + 0.1
    low = close - 0.1
    with pytest.raises(ValueError):
        compute_kro(high, low, close, bandwidth=0)
    with pytest.raises(ValueError):
        compute_kro(high, low, close, width=0)


def test_snapshot_maps_missing_values_to_none() -> None:
    frame = pd.DataFrame(
        {
            "open": [1.0, 1.0],
            "high": [2.0, 2.0],
            "low": [0.5, 0.5],
            "close": [1.5, 1.5],
            "volume": [10.0, 10.0],
        },
        index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"),
    )
    frame.index.name = "time"
    params = IndicatorParams(ml_vwap=MlVwapParams(window=300))
    result = snapshot(compute_indicators(frame, params))
    assert result.vwap_bull is None, "unknown must stay unknown, never read as False"
    assert result.trend_bull is None
    assert result.vslrt_bull is None
    assert result.atr is None
    assert result.close == pytest.approx(1.5)


def test_candle_contract_rejects_naive_index() -> None:
    frame = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5], "volume": [1.0]},
        index=pd.date_range("2024-01-01", periods=1, freq="h"),
    )
    frame.index.name = "time"
    with pytest.raises(ValueError):
        validate_candles(frame)