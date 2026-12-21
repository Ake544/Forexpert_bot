"""Dukascopy tick source: spot FX candles WITH volume (tick volume).

Why this provider exists
------------------------
Spot FX has no centralized volume. Twelve Data returns a null ``volume`` field
for every FX pair, but the strategy's ML VWAP bands are volume-weighted, and the
TradingView charts the strategy was written against show OANDA/FXCM *tick*
volume. Dukascopy publishes the raw tick feed, so aggregating tick counts per bar
reproduces that same quantity instead of guessing at a proxy.

Wire format
-----------
``https://datafeed.dukascopy.com/datafeed/{SYMBOL}/{YYYY}/{MM0}/{DD}/{HH}h_ticks.bi5``

  * the month is ZERO-BASED and zero-padded (January is ``00``)
  * the payload is raw LZMA (stdlib ``lzma``), concatenated fixed-width records:
    ``>IIIff`` = offset_ms, ask, bid, ask_size, bid_size  (20 bytes each)
  * prices are integers scaled by 1000

An hour with no ticks is a 404 (or a zero-byte file) and is simply skipped.
"""
from __future__ import annotations

import logging
import lzma
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from .base import (
    OHLCV_COLUMNS,
    TIMEFRAME_MINUTES,
    CandleSource,
    DataError,
    RateLimitError,
    RateLimiter,
    SymbolNotFound,
    finalize_frame,
    timeframe_duration,
    validate_limit,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://datafeed.dukascopy.com/datafeed"
_TICK = struct.Struct(">IIIff")
PRICE_SCALE = 1000.0

# Cap on a server-sent Retry-After so a bad header cannot stall the loop.
MAX_RETRY_AFTER_SECONDS = 30.0

# pandas offset alias per canonical timeframe, used to bucket ticks into bars.
RESAMPLE_RULES: dict[str, str] = {
    "1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "12h": "12h",
    "1d": "1D", "1w": "1W",
}

# Extra hours fetched beyond the requested window, so the oldest bar is complete
# and the current bar can be trimmed without losing history.
WINDOW_PADDING_HOURS = 6


@dataclass(frozen=True)
class Tick:
    time: pd.Timestamp
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


def normalize_symbol(symbol: str) -> str:
    """``EUR/CHF`` and ``eurchf`` both become ``EURCHF``."""
    return symbol.strip().upper().replace("/", "").replace("-", "")


def hour_url(base_url: str, symbol: str, hour: pd.Timestamp) -> str:
    return (
        f"{base_url.rstrip('/')}/{symbol}/"
        f"{hour.year}/{hour.month - 1:02d}/{hour.day:02d}/{hour.hour:02d}h_ticks.bi5"
    )


def decode_bi5(payload: bytes, hour: pd.Timestamp | None = None) -> list[Tick]:
    """Decode one LZMA-compressed bi5 hour into ticks.

    ``hour`` is the UTC hour the file covers: each record's offset is
    milliseconds *since that hour started*, not an epoch, so the hour must be
    added back or every tick collapses onto the epoch.

    Raises DataError on a truncated file: a partial hour would silently produce
    wrong OHLC, so it must not be treated as "no data".
    """
    if not payload:
        return []
    try:
        raw = lzma.decompress(payload, format=lzma.FORMAT_AUTO)
    except lzma.LZMAError as exc:
        raise DataError(f"Dukascopy payload is not valid LZMA: {exc}") from exc
    if len(raw) % _TICK.size:
        raise DataError(
            f"Dukascopy payload length {len(raw)} is not a multiple of {_TICK.size}"
        )
    base = hour if hour is not None else pd.Timestamp(0, unit="ms", tz="UTC")
    ticks: list[Tick] = []
    for offset_ms, ask, bid, ask_size, bid_size in _TICK.iter_unpack(raw):
        ticks.append(
            Tick(
                time=base + pd.Timedelta(int(offset_ms), unit="ms"),
                bid=bid / PRICE_SCALE,
                ask=ask / PRICE_SCALE,
                bid_size=ask_size,
                ask_size=ask_size,
            )
        )
    return ticks


def iter_hours(start: pd.Timestamp, end: pd.Timestamp) -> Iterator[pd.Timestamp]:
    """Yield every UTC hour in [start, end] inclusive."""
    current = start.floor("h")
    last = end.floor("h")
    while current <= last:
        yield current
        current += pd.Timedelta(1, unit="h")


class DukascopySource:
    """Candle source backed by Dukascopy's public tick feed."""

    name = "dukascopy"

    def __init__(
        self,
        settings: dict[str, Any],
        session: Any | None = None,
        limiter: RateLimiter | None = None,
        root: Path | str | None = None,
    ) -> None:
        self._base_url = str(settings.get("base_url") or DEFAULT_BASE_URL)
        self._price_field = str(settings.get("price_field", "mid"))
        self._volume_mode = str(settings.get("volume_mode", "ticks"))
        self._timeout = float(settings.get("request_timeout_seconds", 20))
        self._max_retries = int(settings.get("max_retries", 4))
        self._backoff = float(settings.get("retry_backoff_seconds", 2.0))
        self._workers = max(1, int(settings.get("max_workers", 4)))
        # The CDN 429s the default python-requests User-Agent outright.
        self._user_agent = str(
            settings.get("user_agent")
            or "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        )
        self._session = session
        self._root = Path(root) if root else None
        self._limiter = limiter or RateLimiter(int(settings.get("requests_per_minute", 120)))
        if self._price_field not in {"mid", "bid", "ask"}:
            raise DataError(f"Unknown dukascopy price_field: {self._price_field!r}")
        if self._volume_mode not in {"ticks", "size"}:
            raise DataError(f"Unknown dukascopy volume_mode: {self._volume_mode!r}")

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    # ------------------------------------------------------------------- fetching
    def _read_hour(self, url: str) -> bytes | None:
        """Return the raw bi5 bytes, or None when the hour simply has no data."""
        if self._root is not None:
            local = self._root / url.split("/datafeed/", 1)[-1]
            if not local.is_file():
                return None
            return local.read_bytes()
        return self._download(url)

    def _download(self, url: str) -> bytes | None:
        import requests
        import time

        session = self._session or requests.Session()
        for attempt in range(self._max_retries + 1):
            self._limiter.wait()
            try:
                response = session.get(url, timeout=self._timeout, headers=self._headers())
            except Exception as exc:  # noqa: BLE001 - any transport error is retryable
                if attempt >= self._max_retries:
                    raise DataError(f"Dukascopy {url}: transport failure: {exc}") from exc
                LOGGER.warning(
                    "dukascopy retry %s/%s for %s: %s",
                    attempt + 1, self._max_retries, url, type(exc).__name__,
                )
                time.sleep(self._backoff * (2**attempt))
                continue

            status = getattr(response, "status_code", 500)
            if status == 404:
                return None  # no ticks traded that hour
            if status in {403, 410}:
                raise SymbolNotFound(f"Dukascopy {url}: HTTP {status} (unknown symbol?)")
            if status in {429, 500, 502, 503, 504}:
                if attempt >= self._max_retries:
                    raise RateLimitError(
                        f"Dukascopy {url}: HTTP {status} after {attempt + 1} attempts"
                    )
                LOGGER.warning(
                    "dukascopy retry %s/%s for %s: HTTP %s",
                    attempt + 1, self._max_retries, url, status,
                )
                time.sleep(self._retry_after(response, self._backoff * (2**attempt)))
                continue
            if status >= 400:
                raise DataError(f"Dukascopy {url}: HTTP {status}")
            return bytes(response.content or b"")
        raise DataError(f"Dukascopy {url}: retries exhausted")

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self._user_agent}

    @staticmethod
    def _retry_after(response: Any, fallback: float) -> float:
        """Honour ``Retry-After`` when the CDN sends one, else use the backoff."""
        value = getattr(response, "headers", {}) or {}
        try:
            seconds = float(value.get("Retry-After", fallback))
        except (TypeError, ValueError):
            return fallback
        return min(max(seconds, 0.0), MAX_RETRY_AFTER_SECONDS)

    def fetch_ticks(
        self, symbol: str, timeframe: str, limit: int | None = None, now: pd.Timestamp | None = None
    ) -> list[Tick]:
        """Download and decode every tick needed to build `limit` bars."""
        wanted = validate_limit(limit or 1000)
        minutes = TIMEFRAME_MINUTES.get(timeframe)
        if minutes is None:
            raise DataError(f"Unsupported timeframe for Dukascopy: {timeframe!r}")
        duration = timeframe_duration(timeframe)
        moment = now if now is not None else pd.Timestamp.now(tz="UTC")

        # Start at the open of the oldest bar we need, minus padding.
        floor_tf = timeframe.replace("d", "D").replace("w", "W")
        newest_closed_open = moment.floor(floor_tf) - duration
        window_start = (
            newest_closed_open
            - duration * (wanted - 1)
            - pd.Timedelta(WINDOW_PADDING_HOURS, unit="h")
        )

        code = normalize_symbol(symbol)
        hours = list(iter_hours(window_start.floor("h"), moment))
        urls = [hour_url(self._base_url, code, hour) for hour in hours]
        LOGGER.debug("dukascopy %s %s: %s hours", code, timeframe, len(urls))

        payloads: list[bytes | None]
        if self._workers > 1:
            with ThreadPoolExecutor(max_workers=self._workers) as pool:
                payloads = list(pool.map(self._read_hour, urls))
        else:
            payloads = [self._read_hour(url) for url in urls]

        ticks: list[Tick] = []
        for hour, payload in zip(hours, payloads):
            if not payload:
                continue
            ticks.extend(decode_bi5(payload, hour))
        ticks.sort(key=lambda t: t.time)
        return ticks

    # ---------------------------------------------------------------------- fetch
    def fetch(
        self, symbol: str, timeframe: str, limit: int | None = None, now: pd.Timestamp | None = None
    ) -> pd.DataFrame:
        wanted = validate_limit(limit or 1000)
        ticks = self.fetch_ticks(symbol, timeframe, wanted, now=now)
        if not ticks:
            raise DataError(f"Dukascopy returned no ticks for {symbol} {timeframe}")

        prices = {
            "bid": [t.bid for t in ticks],
            "ask": [t.ask for t in ticks],
            "bid_size": [t.bid_size for t in ticks],
            "ask_size": [t.ask_size for t in ticks],
        }
        index = pd.DatetimeIndex([t.time for t in ticks], name="time")
        ticks_frame = pd.DataFrame(prices, index=index)
        if self._price_field == "mid":
            ticks_frame["price"] = (ticks_frame["bid"] + ticks_frame["ask"]) / 2.0
        else:
            ticks_frame["price"] = ticks_frame[self._price_field]
        ticks_frame["volume"] = (
            1.0
            if self._volume_mode == "ticks"
            else (ticks_frame["bid_size"] + ticks_frame["ask_size"]) / 2.0
        )

        rule = RESAMPLE_RULES[timeframe]
        bars = ticks_frame.resample(rule).agg(
            {"price": ["first", "max", "min", "last"], "volume": "sum"}
        )
        bars.columns = ["open", "high", "low", "close", "volume"]
        bars = bars.dropna(subset=["open", "high", "low", "close"])

        records = bars[list(OHLCV_COLUMNS)].reset_index().to_dict(orient="records")
        timestamps = list(bars.index)
        frame = finalize_frame(records, timestamps, symbol, timeframe, now=now)
        if frame.empty:
            raise DataError(f"Dukascopy produced no closed bars for {symbol} {timeframe}")
        return frame.iloc[-wanted:]