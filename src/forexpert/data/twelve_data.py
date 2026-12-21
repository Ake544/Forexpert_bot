"""Twelve Data candle source (https://api.twelvedata.com/time_series).

Notable API behaviours this client handles:

  * ``values`` arrives NEWEST-FIRST, so it is reversed to chronological order.
  * ``timezone=UTC`` is requested explicitly; otherwise ``datetime`` is in the
    exchange's local time and daily bars would land on the wrong UTC day.
  * Errors arrive as HTTP 200 with ``{"status": "error", "code": ..., ...}``, so
    the body must be inspected even on a successful response.
  * The current forming bar IS included and is removed by the shared finalizer.

The API key is read from config (`api_key: ${TWELVE_DATA_API_KEY}`) and is never
logged: request URLs are logged with the key stripped.
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .base import (
    OHLCV_COLUMNS,
    TWELVE_DATA_INTERVALS,
    CandleSource,
    DataError,
    RateLimitError,
    RateLimiter,
    SymbolNotFound,
    finalize_frame,
    validate_limit,
)

LOGGER = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
RETRYABLE_CODES = {"429", "500", "internal-error", "gateway-timeout", "service-unavailable"}


def normalize_symbol(symbol: str) -> str:
    """``EURCHF`` -> ``EUR/USD``; already-slashed or crypto symbols pass through.

    Twelve Data addresses spot FX with a slash and crypto without one, so the
    only transformation needed is joining two 3-letter alphabetic halves.
    """
    cleaned = symbol.strip().upper()
    if "/" in cleaned:
        return cleaned
    if len(cleaned) == 6 and cleaned.isalpha():
        return f"{cleaned[:3]}/{cleaned[3:]}"
    return cleaned


class TwelveDataSource:
    """Candle source backed by the Twelve Data REST API."""

    name = "twelve_data"

    def __init__(
        self,
        settings: dict[str, Any],
        session: Any | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self._base_url = str(settings["base_url"]).rstrip("/")
        self._api_key = str(settings.get("api_key", "")).strip()
        self._intervals = settings.get("interval_map") or TWELVE_DATA_INTERVALS
        self._outputsize = int(settings.get("outputsize", 1000))
        self._timeout = float(settings.get("request_timeout_seconds", 20))
        self._max_retries = int(settings.get("max_retries", 4))
        self._backoff = float(settings.get("retry_backoff_seconds", 2.0))
        self._session = session
        self._limiter = limiter or RateLimiter(int(settings.get("requests_per_minute", 8)))
        if not self._api_key:
            raise DataError(
                "Twelve Data API key is empty; set TWELVE_DATA_API_KEY in config/.env"
            )

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    # ------------------------------------------------------------------ request
    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        import requests  # imported lazily so tests can inject a session

        session = self._session or requests.Session()
        safe = {k: v for k, v in params.items() if k != "apikey"}
        for attempt in range(self._max_retries + 1):
            self._limiter.wait()
            response = session.get(
                f"{self._base_url}{path}",
                params=params,
                timeout=self._timeout,
            )
            status = getattr(response, "status_code", 500)
            if status in RETRYABLE_STATUS:
                self._sleep_before_retry(attempt, path, safe, f"HTTP {status}")
                continue
            if status >= 400:
                raise self._error_for_status(path, safe, status)
            payload = response.json()
            if payload.get("status") == "error":
                self._raise_or_retry(attempt, path, safe, payload)
            return payload
        raise RateLimitError(f"Twelve Data {path} {safe}: retries exhausted")

    def _sleep_before_retry(
        self, attempt: int, path: str, params: dict[str, Any], reason: str
    ) -> None:
        LOGGER.warning(
            "twelve_data retry %s/%s for %s %s: %s",
            attempt + 1, self._max_retries, path, params, reason,
        )
        self._sleep(self._backoff * (2**attempt))

    def _raise_or_retry(
        self, attempt: int, path: str, params: dict[str, Any], payload: dict[str, Any]
    ) -> None:
        code = str(payload.get("code", ""))
        message = str(payload.get("message", "unknown error"))
        if code in {"404", "invalid-symbol"} or "invalid symbol" in message.lower():
            raise SymbolNotFound(f"Twelve Data: {params.get('symbol')} ({message})")
        if code in RETRYABLE_CODES:
            self._sleep_before_retry(attempt, path, params, f"{code}: {message}")
            return
        raise DataError(f"Twelve Data {path} {params}: {code}: {message}")

    @staticmethod
    def _error_for_status(path: str, params: dict[str, Any], status: int) -> DataError:
        if status == 404:
            return SymbolNotFound(f"Twelve Data {path} {params}: HTTP 404")
        if status == 401:
            return DataError("Twelve Data rejected the API key (HTTP 401)")
        return DataError(f"Twelve Data {path} {params}: HTTP {status}")

    @staticmethod
    def _sleep(seconds: float) -> None:
        import time

        time.sleep(seconds)

    # -------------------------------------------------------------------- fetch
    def fetch(
        self, symbol: str, timeframe: str, limit: int | None = None, now: pd.Timestamp | None = None
    ) -> pd.DataFrame:
        wanted = validate_limit(limit or self._outputsize)
        interval = self._interval(timeframe)
        payload = self._get(
            "/time_series",
            {
                "symbol": normalize_symbol(symbol),
                "interval": interval,
                "outputsize": min(max(wanted, 1), self._outputsize),
                "timezone": "UTC",
                "format": "JSON",
                "apikey": self._api_key,
            },
        )
        values = payload.get("values") or []
        if not values:
            raise DataError(
                f"Twelve Data returned no candles for {symbol} {timeframe} "
                f"(interval={interval})"
            )
        # Newest first -> reverse into chronological order.
        rows = list(reversed(values))[:wanted]
        records = [
            {column: _as_float(row.get(column)) for column in OHLCV_COLUMNS} for row in rows
        ]
        timestamps = [row.get("datetime") for row in rows]
        frame = finalize_frame(records, timestamps, symbol, timeframe, now=now)
        if frame.empty:
            raise DataError(
                f"Twelve Data returned only forming bars for {symbol} {timeframe}; "
                f"cannot compute indicators yet"
            )
        return frame

    def _interval(self, timeframe: str) -> str:
        try:
            return str(self._intervals[timeframe])
        except KeyError as exc:
            raise DataError(f"Unsupported timeframe for Twelve Data: {timeframe!r}") from exc


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None