"""Candle sources and the provider factory.

Usage from the runner::

    sources = build_sources(config.data)
    frame = sources[symbol_config.provider].fetch(symbol_config.symbol,
                                                 symbol_config.timeframe, limit)
"""
from __future__ import annotations

from typing import Any, Mapping

from .base import (
    OHLCV_COLUMNS,
    TIMEFRAME_MINUTES,
    CandleSource,
    DataError,
    RateLimitError,
    RateLimiter,
    SymbolNotFound,
    drop_forming_bars,
    empty_frame,
    validate_limit,
)
from .binance import BinanceSource
from .csv_source import CsvSource
from .dukascopy import DukascopySource, Tick, decode_bi5
from .mt5_source import Mt5Source, available_symbols
from .twelve_data import TwelveDataSource
from .yfinance import YFinanceSource

__all__ = [
    "OHLCV_COLUMNS",
    "TIMEFRAME_MINUTES",
    "BinanceSource",
    "CandleSource",
    "CsvSource",
    "DataError",
    "DukascopySource",
    "Mt5Source",
    "RateLimitError",
    "RateLimiter",
    "SymbolNotFound",
    "Tick",
    "TwelveDataSource",
    "YFinanceSource",
    "available_symbols",
    "build_source",
    "build_sources",
    "decode_bi5",
    "drop_forming_bars",
    "empty_frame",
    "validate_limit",
]

# Default per-minute ceilings: Yahoo Finance is public and rate-limited; MT5 reads
# from the local terminal over IPC — there is no external quota to respect.
DEFAULT_RPM = {
    "twelve_data": 8,
    "binance": 60,
    "dukascopy": 240,
    "mt5": 10**9,
    "csv": 10**9,
    "yfinance": 60,
}


def _section(data: Mapping[str, Any], provider: str) -> dict[str, Any]:
    merged = dict(data.get(provider) or {})
    merged.setdefault(
        "base_url",
        {
            "twelve_data": "https://api.twelvedata.com",
            "binance": "https://api.binance.com",
            "dukascopy": "https://datafeed.dukascopy.com/datafeed",
        }.get(provider, ""),
    )
    for key in ("request_timeout_seconds", "max_retries", "retry_backoff_seconds"):
        if key in data:
            merged.setdefault(key, data[key])
    merged.setdefault("requests_per_minute", DEFAULT_RPM.get(provider, 8))
    return merged


def build_source(provider: str, data: Mapping[str, Any]) -> CandleSource:
    """Create a single candle source for `provider`."""
    name = provider.strip().lower()
    if name == "twelve_data":
        return TwelveDataSource(_section(data, "twelve_data"))
    if name == "binance":
        return BinanceSource(_section(data, "binance"))
    if name == "dukascopy":
        return DukascopySource(_section(data, "dukascopy"))
    if name == "mt5":
        return Mt5Source(_section(data, "mt5"))
    if name == "csv":
        return CsvSource(_section(data, "csv"))
    if name == "yfinance":
        return YFinanceSource(_section(data, "yfinance"))
    raise DataError(f"Unknown data provider: {provider!r}")


def build_sources(
    data: Mapping[str, Any], providers: set[str] | None = None
) -> dict[str, CandleSource]:
    """One shared instance per provider, so rate limiters are shared too."""
    wanted = providers or {p for p in DEFAULT_RPM if p != "csv"}
    sources = {name: build_source(name, data) for name in sorted(wanted)}
    sources.setdefault("csv", build_source("csv", data))
    return sources