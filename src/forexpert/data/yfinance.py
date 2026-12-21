"""Yahoo Finance candle source — free, no API key, no terminal.

Yahoo Finance is a public HTTP endpoint, so it runs headless on any Linux VPS
with no local terminal and no API key. Caveats:

* Yahoo Finance has no 4h interval; 4h is resampled from 1h.
* Spot FX volume is null on Yahoo Finance (ML-VWAP becomes close-weighted).
* Symbol format: ``BTCUSDT`` -> ``BTC-USD``.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .base import (
    CandleSource,
    DataError,
    RateLimiter,
    drop_forming_bars,
    finalize_frame,
    validate_limit,
)

LOGGER = logging.getLogger(__name__)

# Yahoo Finance has no 4h bar; fetch 1h and resample to 4h below.
_INTERVAL_MAP: dict[str, str] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "1h",
    "1d": "1d",
}


class YFinanceSource:
    """Candle source backed by Yahoo Finance (free, no API key)."""

    name = "yfinance"

    def __init__(self, settings: dict[str, Any]) -> None:
        self._settings = dict(settings)
        self._limiter = RateLimiter(int(settings.get("requests_per_minute", 60)))

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    def _yahoo_symbol(self, symbol: str) -> str:
        """Convert symbol for Yahoo Finance.

        Crypto: ``BTCUSDT`` -> ``BTC-USD``
        FX: ``EURUSD`` -> ``EURUSD=X``, ``AUDEUR`` -> ``AUDEUR=X``
        """
        s = symbol.strip().upper()
        if s.endswith("USDT"):
            return s[:-4] + "-USD"
        if not s.endswith("=X") and not s.endswith("-USD"):
            return s + "=X"
        return s

    def fetch(
        self,
        symbol: str,
        timeframe: str,
        limit: int | None = None,
        now: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        import yfinance as yf  # noqa: PLC0415 - optional dependency

        wanted = validate_limit(limit or 1000)
        yahoo_symbol = self._yahoo_symbol(symbol)
        interval = _INTERVAL_MAP.get(timeframe, "1h")

        self._limiter.wait()
        ticker = yf.Ticker(yahoo_symbol)
        frame = ticker.history(period="max", interval=interval, auto_adjust=False)
        if frame.empty:
            raise DataError(
                f"Yahoo Finance returned no candles for {yahoo_symbol} {timeframe}"
            )

        frame = frame.rename(columns=str.lower)
        records = [
            {
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
            }
            for r in frame.itertuples()
        ]
        timestamps = [int(ts.timestamp() * 1000) for ts in frame.index]
        out = finalize_frame(
            records, timestamps, symbol, timeframe, now=now, timestamp_unit="ms"
        )

        # Yahoo Finance has no 4h interval: resample 1h -> 4h.
        if timeframe == "4h" and interval == "1h":
            out = (
                out.resample("4h")
                .agg(
                    {
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                    }
                )
                .dropna()
            )

        out = drop_forming_bars(out, timeframe)

        # Sanitize invalid OHLC: Yahoo Finance daily data sometimes returns
        # high < open/close or low > open/close. Clamp so the invariant holds.
        out["high"] = out[["high", "open", "close"]].max(axis=1)
        out["low"] = out[["low", "open", "close"]].min(axis=1)

        return out.iloc[-wanted:]
