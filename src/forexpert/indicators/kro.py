"""Port of `Triple Confirmation Kernel Regression Oscillator Overlay` (QuantraSystems).

Source of truth: the `DynamicFunctions` library (v3) supplied by the strategy
author, plus the overlay call site in `Indicators.txt` (lines 926-1152).

    Wave = waveCalculation(source, bandwidth, width)                 # :1007
    Ep   = kernelRegression(source, bandwidth, 'Epanechnikov')       # :1010
    Lo   = kernelRegression(source, bandwidth, 'Logistic')           # :1011
    Wa   = kernelRegression(source, bandwidth, 'Wave')               # :1012
    AV   = math.avg(Ep, Lo, Wa) + close                              # :1015
    Mid  = SMA(AV, sdLook)                                           # :1016
    [_, u1, l1] = stdv_bands(AV, sdLook, sdMult / 2)                 # :1021
    [_, u2, l2] = stdv_bands(AV, sdLook, sdMult)                     # :1022

The library rescales the source by ``1 / syminfo.mintick`` and then descales
each result, so `kernelRegression` contributes only ``kr * mintick`` to `AV`
(a ~1e-8 adjustment for FX). The bands are therefore, to numerical precision,
`SMA(AV, sdLook) ± sdMult * Stdev(AV, sdLook)`. We keep the full kernel maths
anyway so the port matches the library bar-for-bar.

Confirmation used by the strategy: the candle touches the **outer** lower band
(buy) or upper band (sell).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

KERNEL_TYPES = ("Epanechnikov", "Logistic", "Wave")


@dataclass(frozen=True)
class KroResult:
    wave: pd.Series
    mid: pd.Series
    upper_inner: pd.Series
    lower_inner: pd.Series
    upper_outer: pd.Series
    lower_outer: pd.Series
    lower_touch: pd.Series
    upper_touch: pd.Series


def _kernel(x: np.ndarray, kernel_type: str) -> np.ndarray:
    """The library's `kernel(source, kernel_type)` (v3)."""
    if kernel_type == "Epanechnikov":
        return np.where(np.abs(x) <= 1.0, 0.75 * (1.0 - x * x), 0.0)
    if kernel_type == "Logistic":
        return 1.0 / np.exp(x + 2.0 + np.exp(-x))
    if kernel_type == "Wave":
        return np.where(
            np.abs(x) <= 0.5, (1.0 - np.abs(x)) * np.cos(np.pi * x), 0.0
        )
    raise ValueError(f"Unknown kernel type: {kernel_type!r}")


def _kernel_weights(length: int, kernel_type: str) -> np.ndarray:
    i = np.arange(length, dtype=float)
    base = (i * i) / float(length * length)
    return _kernel(base, kernel_type)


def _causal_sum(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``y[t] = sum_i weights[i] * values[t - i]`` with a growing warm-up window."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    length = len(weights)
    if n == 0 or length == 0:
        return out
    warmup = min(length - 1, n)
    for t in range(warmup):
        size = t + 1
        out[t] = float(np.dot(values[t::-1][:size], weights[:size]))
    if n >= length:
        out[length - 1:] = np.convolve(values, weights, mode="valid")
    return out


def _kernel_regression(
    values: np.ndarray, bandwidth: int, kernel_type: str
) -> np.ndarray:
    """``kernelRegression(src, bandwidth, kernel_type)`` from the library."""
    weights = _kernel_weights(bandwidth, kernel_type)
    weighted = _causal_sum(values, weights)

    n = len(values)
    kernelsum = np.full(n, np.nan, dtype=float)
    warmup = min(bandwidth - 1, n)
    for t in range(warmup):
        kernelsum[t] = float(weights[: t + 1].sum())
    if n >= bandwidth:
        kernelsum[bandwidth - 1:] = float(weights.sum())

    out = np.full(n, np.nan, dtype=float)
    valid = (
        np.isfinite(weighted)
        & np.isfinite(kernelsum)
        & (kernelsum != 0.0)
        & (values != 0.0)
    )
    out[valid] = (
        values[valid] - weighted[valid] / kernelsum[valid]
    ) / values[valid]
    return out


def _wave_calculation(
    values: np.ndarray, bandwidth: int, width: float
) -> np.ndarray:
    """``waveCalculation(source, bandwidth, width)`` from the library."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n == 0 or width <= 0:
        return out

    # Warm-up: bar t (1 .. bandwidth-1) uses actual = t and i = 0..t.
    for t in range(1, min(bandwidth, n)):
        actual = t
        i = np.arange(actual + 1, dtype=float)
        val = (i * i) / float(actual * actual) / width
        w = np.where(val <= 0.5, (1.0 - val) * np.cos(np.pi * val), 0.0)
        total = float(w.sum())
        if total != 0.0:
            out[t] = float(np.dot(values[t::-1][: actual + 1], w)) / total

    # Full window: actual = bandwidth, i = 0..bandwidth (bandwidth + 1 weights).
    if n > bandwidth:
        actual = bandwidth
        i = np.arange(actual + 1, dtype=float)
        val = (i * i) / float(actual * actual) / width
        w = np.where(val <= 0.5, (1.0 - val) * np.cos(np.pi * val), 0.0)
        total = float(w.sum())
        if total != 0.0:
            out[actual:] = np.convolve(values, w, mode="valid") / total
    return out


def _sma(values: pd.Series, length: int) -> pd.Series:
    return values.rolling(length, min_periods=1).mean()


def _stdev(values: pd.Series, length: int) -> pd.Series:
    # Population SD (ddof=0) matches the library's sumSquares / count.
    return values.rolling(length, min_periods=1).std(ddof=0)


def compute_kro(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    bandwidth: int = 300,
    width: float = 2.0,
    sd_lookback: int = 150,
    sd_mult: float = 3.0,
    mintick: float = 0.01,
) -> KroResult:
    """Compute the KRO overlay bands and the lower/upper touch flags."""
    if bandwidth < 1:
        raise ValueError("bandwidth must be >= 1")
    if width <= 0:
        raise ValueError("width must be > 0")
    if sd_lookback < 1:
        raise ValueError("sd_lookback must be >= 1")
    if sd_mult <= 0:
        raise ValueError("sd_mult must be > 0")

    close_values = close.to_numpy(dtype=float)
    n = len(close_values)

    ep = _kernel_regression(close_values, bandwidth, "Epanechnikov")
    lo = _kernel_regression(close_values, bandwidth, "Logistic")
    wa = _kernel_regression(close_values, bandwidth, "Wave")

    index = close.index
    ep_s = pd.Series(ep, index=index)
    lo_s = pd.Series(lo, index=index)
    wa_s = pd.Series(wa, index=index)
    kernels = (ep_s + lo_s + wa_s) / 3.0
    # The Pine descales each regression, so the kernel contributes kr * mintick.
    av = close + kernels * mintick
    av = av.where(ep_s.notna() & lo_s.notna() & wa_s.notna())

    basis = _sma(av, sd_lookback)
    dev = _stdev(av, sd_lookback)
    inner = sd_mult / 2.0
    upper_inner = basis + inner * dev
    lower_inner = basis - inner * dev
    upper_outer = basis + sd_mult * dev
    lower_outer = basis - sd_mult * dev

    wave = pd.Series(_wave_calculation(close_values, bandwidth, width), index=index)

    lower_touch = pd.Series(np.nan, index=index, dtype=float)
    upper_touch = pd.Series(np.nan, index=index, dtype=float)
    valid_lower = lower_outer.notna()
    lower_touch[valid_lower] = (low[valid_lower] <= lower_outer[valid_lower]).astype(
        float
    )
    valid_upper = upper_outer.notna()
    upper_touch[valid_upper] = (high[valid_upper] >= upper_outer[valid_upper]).astype(
        float
    )

    return KroResult(
        wave=wave,
        mid=basis,
        upper_inner=upper_inner,
        lower_inner=lower_inner,
        upper_outer=upper_outer,
        lower_outer=lower_outer,
        lower_touch=lower_touch,
        upper_touch=upper_touch,
    )