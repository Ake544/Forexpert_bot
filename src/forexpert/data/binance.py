"""Binance public-klines candle source (no API key required).

Only the public ``/api/v3/klines`` endpoint is used, so nothing here needs the
account credentials. Binance addresses FX perpetuals as ``<PAIR>USDT``, so a
bare 6-letter FX symbol is suffixed; crypto tickers that already end in a quote
asset are left alone.
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .base import (
    OHLCV_COLUMNS,
    BINANCE_INTERVALS,
    CandleSource,
    DataError,
    RateLimitError,
    RateLimiter,
    SymbolNotFound,
    finalize_frame,
    validate_limit,
)

LOGGER = logging.getLogger(__name__)

# Column positions inside one Binance kline array.
_OPEN_TIME, _OPEN, _HIGH, _LOW, _CLOSE, _VOLUME = 0, 1, 2, 3, 4, 5

QUOTE_ASSETS = ("USDT", "USDC", "BUSD", "TUSD", "FDUSD", "BTC", "ETH", "BNB")


def normalize_symbol(symbol: str) -> str:
    """``EURCHF`` -> ``EURCHFUSDT``; ``BTCUSDT`` is already a Binance symbol."""
    cleaned = symbol.strip().upper()
    if cleaned.endswith(QUOTE_ASSETS):
        return cleaned
    return f"{cleaned}USDT"


class BinanceSource:
    """Candle source backed by Binance's public REST API."""

    name = "binance"

    def __init__(
        self,
        settings: dict[str, Any],
        session: Any | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self._base_url = str(settings["base_url"]).rstrip("/")
        self._limit = int(settings.get("limit", 1000))
        self._timeout = float(settings.get("request_timeout_seconds", 20))
        self._max_retries = int(settings.get("max_retries", 4))
        self._backoff = float(settings.get("retry_backoff_seconds", 2.0))
        self._session = session
        self._limiter = limiter or RateLimiter(int(settings.get("requests_per_minute", 60)))
        self._intervals = settings.get("interval_map") or BINANCE_INTERVALS

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    def _get(self, path: str, params: dict[str, Any]) -> Any:
        import requests
        import time

        session = self._session or requests.Session()
        for attempt in range(self._max_retries + 1):
            self._limiter.wait()
            response = session.get(f"{self._base_url}{path}", params=params, timeout=self._timeout)
            status = getattr(response, "status_code", 500)
            if status in {429, 500, 502, 503, 504}:
                LOGGER.warning(
                    "binance retry %s/%s for %s %s: HTTP %s",
                    attempt + 1, self._max_retries, path, params, status,
                )
                time.sleep(self._backoff * (2**attempt))
                continue
            if status in (400, 404):
                raise SymbolNotFound(f"Binance {path} {params}: HTTP {status}")
            if status >= 400:
                raise DataError(f"Binance {path} {params}: HTTP {status}")
            return response.json()
        raise RateLimitError(f"Binance {path} {params}: retries exhausted")

    def fetch(
        self, symbol: str, timeframe: str, limit: int | None = None, now: pd.Timestamp | None = None
    ) -> pd.DataFrame:
        wanted = validate_limit(limit or self._limit)
        if timeframe not in self._intervals:
            raise DataError(f"Unsupported timeframe for Binance: {timeframe!r}")
        rows = self._get(
            "/api/v3/klines",
            {
                "symbol": normalize_symbol(symbol),
                "interval": self._intervals[timeframe],
                "limit": min(wanted, 1000),
            },
        )
        if not isinstance(rows, list) or not rows:
            raise DataError(f"Binance returned no klines for {symbol} {timeframe}")

        rows = rows[:wanted]
        records = [
            {
                "open": float(row[_OPEN]),
                "high": float(row[_HIGH]),
                "low": float(row[_LOW]),
                "close": float(row[_CLOSE]),
                "volume": float(row[_VOLUME]),
            }
            for row in rows
        ]
        timestamps = [int(row[_OPEN_TIME]) for row in rows]
        frame = finalize_frame(
            records, timestamps, symbol, timeframe, now=now, timestamp_unit="ms"
        )
        if frame.empty:
            raise DataError(
                f"Binance returned only the forming bar for {symbol} {timeframe}"
            )
        return frame