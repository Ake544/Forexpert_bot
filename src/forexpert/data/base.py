"""Shared candle-source plumbing: canonical frame, forming-bar removal, rate limiting.

Every provider must return the SAME frame shape so nothing downstream needs to
know where the data came from:

    index   : DatetimeIndex named 'time', tz-aware UTC, strictly increasing
    columns : open, high, low, close, volume

Two invariants are enforced here rather than in each provider:

  * Only CLOSED candles. Providers return the still-forming bar; feeding it to
    the indicators would produce look-ahead bias and then a signal that vanishes
    when the bar settles. ``drop_forming_bars`` removes it using the bar's own
    duration, so no provider-specific "is the market open" logic is needed.
  * Rate limiting is shared across symbols. With ~19 symbols on the Twelve Data
    free tier (8 requests/minute) an unthrottled loop gets 429s within seconds.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Protocol

import pandas as pd

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")

# Minutes per supported timeframe. Used only to derive a bar's close time.
TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "6h": 360,
    "12h": 720,
    "1d": 1440,
    "1w": 10080,
}

# Twelve Data / Binance spellings for our canonical timeframe names.
TWELVE_DATA_INTERVALS: dict[str, str] = {
    "1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "12h": "12h",
    "1d": "1day", "1w": "1week",
}

BINANCE_INTERVALS: dict[str, str] = {
    "1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "12h": "12h",
    "1d": "1d", "1w": "1w",
}


class DataError(RuntimeError):
    """Raised when a provider returns something unusable."""


class SymbolNotFound(DataError):
    """The provider does not know this symbol/interval pair."""


class RateLimitError(DataError):
    """The provider is throttling us and retries were exhausted."""


class CandleSource(Protocol):
    """Fetches closed candles for one symbol."""

    name: str

    def fetch(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Return up to `limit` closed candles, oldest first."""
        ...


class RateLimiter:
    """Simple thread-safe spacing limiter: at most `per_minute` calls per minute."""

    def __init__(self, per_minute: int) -> None:
        self._min_interval = 60.0 / max(1, int(per_minute))
        self._lock = threading.Lock()
        self._next_slot = 0.0

    @property
    def min_interval(self) -> float:
        return self._min_interval

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next_slot - now)
            self._next_slot = max(now, self._next_slot) + self._min_interval
        if delay > 0:
            time.sleep(delay)


def timeframe_duration(timeframe: str) -> pd.Timedelta:
    try:
        return pd.Timedelta(TIMEFRAME_MINUTES[timeframe], unit="m")
    except KeyError as exc:
        raise DataError(f"Unsupported timeframe: {timeframe!r}") from exc


def drop_forming_bars(
    frame: pd.DataFrame, timeframe: str, now: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Remove trailing bars whose close time is still in the future."""
    duration = timeframe_duration(timeframe)
    if frame.empty:
        return frame
    moment = now if now is not None else pd.Timestamp.now(tz="UTC")
    if moment.tz is None:
        raise DataError("`now` must be timezone-aware")
    kept = frame.loc[frame.index + duration <= moment]
    return kept


def empty_frame() -> pd.DataFrame:
    frame = pd.DataFrame(columns=list(OHLCV_COLUMNS))
    frame.index = pd.DatetimeIndex([], tz="UTC", name="time")
    return frame


def finalize_frame(
    records: list[dict[str, Any]],
    timestamps: list[Any],
    symbol: str,
    timeframe: str,
    now: pd.Timestamp | None = None,
    *,
    timestamp_unit: str | None = None,
) -> pd.DataFrame:
    """Build the canonical frame: sort, dedupe, drop forming bars, coerce dtypes.

    ``timestamp_unit`` matters for providers that send epoch integers (Binance
    uses milliseconds); without it a bare integer would be read as nanoseconds.
    """
    if not records:
        return empty_frame()
    index = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True, unit=timestamp_unit))
    frame = pd.DataFrame(records, columns=list(OHLCV_COLUMNS))
    frame.index = index
    frame.index.name = "time"
    for column in OHLCV_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        frame = frame[~frame.index.duplicated(keep="last")]
    frame = drop_forming_bars(frame, timeframe, now=now)
    if frame.empty:
        return empty_frame()
    if frame[["open", "high", "low", "close"]].isna().any().any():
        raise DataError(f"{symbol} {timeframe}: provider returned rows with missing OHLC")
    return frame


def validate_limit(limit: int) -> int:
    value = int(limit)
    if value <= 0:
        raise DataError("limit must be positive")
    return value


def invert_symbol(symbol: str) -> str | None:
    """AUDGBP -> GBPAUD, for brokers that only quote the inverse of a cross."""
    base = symbol.upper().replace("/", "").replace("_", "")
    if len(base) != 6:
        return None
    return base[3:] + base[:3]


def invert_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Quote the same market the other way round: AUDGBP -> 1/GBPAUD.

    ``high`` and ``low`` must swap sides, because 1/x is monotonic *decreasing*.
    Volume is untouched — it counts trades in the same market either way. The
    result still satisfies ``high >= max(open,close) >= min(open,close) >= low``
    as long as every price is positive.
    """
    if frame.empty:
        return frame
    prices = frame[["open", "high", "low", "close"]]
    if (prices <= 0).any().any():
        raise DataError("cannot invert a frame containing non-positive prices")
    out = frame.copy()
    out["open"] = 1.0 / frame["open"]
    out["close"] = 1.0 / frame["close"]
    out["high"] = 1.0 / frame["low"]
    out["low"] = 1.0 / frame["high"]
    return out