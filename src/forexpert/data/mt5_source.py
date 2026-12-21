"""MetaTrader 5 candle source — real FX volume from a broker terminal.

Why MT5
-------
Spot FX has no centralized volume: Twelve Data returns a null ``volume`` for
every FX pair, Dukascopy is unreachable from this network, and the strategy's
ML VWAP bands are volume-weighted. MT5 gives us the broker's **tick volume**
per bar — the same quantity TradingView's OANDA/FXCM charts display — plus
matching OHLC, with no third-party API quota.

Connection requirements
-----------------------
  * the MetaTrader 5 terminal installed and logged into a (demo) account
  * the ``MetaTrader5`` pip package (this environment: Windows only)
  * optional ``login``/``password``/``server`` in config/.env when the
    terminal should log in itself rather than reuse its own session

The terminal is a single shared resource, so one source instance is reused for
every symbol and is initialized only once.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .base import (
    OHLCV_COLUMNS,
    CandleSource,
    DataError,
    RateLimiter,
    SymbolNotFound,
    finalize_frame,
    invert_frame,
    invert_symbol,
    validate_limit,
)

LOGGER = logging.getLogger(__name__)

# Our timeframe names -> MetaTrader 5 terminal constants. MT5 has no 2h/6h/12h,
# so those are rejected instead of being silently rounded to something else.
_TIMEFRAME_ATTR: dict[str, str] = {
    "1m": "TIMEFRAME_M1",
    "3m": "TIMEFRAME_M3",
    "5m": "TIMEFRAME_M5",
    "15m": "TIMEFRAME_M15",
    "30m": "TIMEFRAME_M30",
    "1h": "TIMEFRAME_H1",
    "2h": "TIMEFRAME_H2",
    "4h": "TIMEFRAME_H4",
    "6h": "TIMEFRAME_H6",
    "12h": "TIMEFRAME_H12",
    "1d": "TIMEFRAME_D1",
    "1w": "TIMEFRAME_W1",
}

# `time` in MT5 rates is epoch seconds; every other rate field is a float/int.
_VOLUME_FIELDS = {"tick_volume": "tick_volume", "real_volume": "real_volume"}

INSTALL_HINT = (
    "The MetaTrader5 package requires the MetaTrader 5 terminal on Windows. "
    "Install it from metatrader5.com, log into a demo account, then "
    "`pip install MetaTrader5`."
)


class Mt5Source:
    """Candle source backed by a local MetaTrader 5 terminal."""

    name = "mt5"

    def __init__(self, settings: dict[str, Any], mt5: Any | None = None) -> None:
        self._settings = dict(settings)
        self._mt5 = mt5
        self._connected = False
        self._volume_mode = str(settings.get("volume_mode", "tick_volume"))
        self._symbol_suffix = str(settings.get("symbol_suffix", "") or "")
        self._terminal_path = str(settings.get("terminal_path") or "") or None
        self._login = int(settings.get("login", 0) or 0)
        self._password = str(settings.get("password") or "")
        self._server = str(settings.get("server") or "")
        self._timeout = float(settings.get("request_timeout_seconds", 20))
        self._limiter = RateLimiter(int(settings.get("requests_per_minute", 10**9)))
        if self._volume_mode not in _VOLUME_FIELDS:
            raise DataError(f"Unknown mt5 volume_mode: {self._volume_mode!r}")
        if self._terminal_path and not Path(self._terminal_path).is_file():
            raise DataError(
                f"mt5.terminal_path points to a missing file: {self._terminal_path!r}. "
                f"Set it to your MetaTrader 5 terminal64.exe path in config.yaml "
                f"(e.g. C:\\Program Files\\MetaTrader 5\\terminal64.exe), or leave it "
                f"blank to reuse the terminal's own session."
            )

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    # ----------------------------------------------------------------- session
    def _module(self) -> Any:
        if self._mt5 is not None:
            return self._mt5
        try:
            import MetaTrader5 as mt5  # noqa: PLC0415 - optional, platform-specific
        except ImportError as exc:
            raise DataError(f"MetaTrader5 package is not installed. {INSTALL_HINT}") from exc
        self._mt5 = mt5
        return mt5

    def connect(self) -> Any:
        """Initialize the terminal connection once; reuse it for every symbol."""
        mt5 = self._module()
        if self._connected:
            return mt5

        if self._terminal_path:
            ok = bool(mt5.initialize(path=self._terminal_path))
        else:
            ok = bool(mt5.initialize())
        if not ok:
            hint = INSTALL_HINT
            if self._terminal_path:
                hint = (
                    f"Could not initialize MetaTrader 5 at {self._terminal_path!r}. "
                    f"Check that the path is correct and the terminal is installed. "
                    f"Leave mt5.terminal_path blank to reuse the terminal's own session."
                )
            raise DataError(
                f"MetaTrader5 initialize failed: {mt5.last_error()}. {hint}"
            )
        self._connected = True

        if self._login:
            if not mt5.login(self._login, password=self._password, server=self._server):
                raise DataError(f"MetaTrader5 login failed: {mt5.last_error()}")
        terminal = mt5.terminal_info()
        path = getattr(terminal, "path", "?") if terminal else self._terminal_path
        LOGGER.info(
            "metaTrader5 connected (terminal=%s, account=%s)",
            path,
            _account_number(mt5),
        )
        return mt5

    def close(self) -> None:
        if self._connected and self._mt5 is not None:
            self._mt5.shutdown()
            self._connected = False

    def __enter__(self) -> "Mt5Source":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ----------------------------------------------------------------- mapping
    def symbol_for(self, symbol: str) -> str:
        """Apply the broker's symbol suffix, e.g. ``EURCHF`` -> ``EURCHF.pro``."""
        return f"{symbol.strip().upper()}{self._symbol_suffix}"

    @staticmethod
    def _timeframe(mt5: Any, timeframe: str) -> int:
        attr = _TIMEFRAME_ATTR.get(timeframe)
        value = getattr(mt5, attr, None) if attr else None
        if value is None:
            raise DataError(
                f"MetaTrader 5 has no timeframe {timeframe!r}; "
                f"supported: {', '.join(sorted(_TIMEFRAME_ATTR))}"
            )
        return int(value)

    def _ensure_symbol(self, mt5: Any, broker_symbol: str) -> None:
        info = mt5.symbol_info(broker_symbol)
        if info is None:
            raise SymbolNotFound(
                f"MetaTrader 5 does not know {broker_symbol!r}. "
                f"Check symbols in the terminal, or set mt5.symbol_suffix."
            )
        # Always (re)select, even when already visible: this subscribes the
        # symbol and refreshes the terminal's history cache, which a cold
        # terminal can otherwise serve stale.
        if not mt5.symbol_select(broker_symbol, True):
            raise SymbolNotFound(f"MetaTrader 5 could not activate {broker_symbol!r}")

    def _resolve_symbol(self, mt5: Any, symbol: str) -> tuple[str, bool]:
        """Find the broker's name for `symbol`, falling back to its inverse.

        Many brokers quote only one direction of a cross (GBPAUD but not
        AUDEUR). Rather than dropping the symbol, fetch the inverse and flip it.
        """
        direct = self.symbol_for(symbol)
        try:
            self._ensure_symbol(mt5, direct)
            return direct, False
        except SymbolNotFound as first_error:
            inverse = invert_symbol(symbol)
            if inverse is None:
                raise first_error
            alternative = self.symbol_for(inverse)
            try:
                self._ensure_symbol(mt5, alternative)
            except SymbolNotFound:
                raise first_error from None
            LOGGER.info(
                "%s is not offered by this broker; quoting the inverse %s",
                direct, alternative,
            )
            return alternative, True

    # ---------------------------------------------------------------------- tick
    def tick(self, symbol: str, broker_symbol: str | None = None) -> tuple[float, float] | None:
        """Current bid/ask for the live-touch watcher, or None when unavailable."""
        mt5 = self.connect()
        info = mt5.symbol_info_tick(broker_symbol or symbol)
        if info is None:
            return None
        return (float(info.bid), float(info.ask))

    # -------------------------------------------------------------------- fetch
    def fetch(
        self,
        symbol: str,
        timeframe: str,
        limit: int | None = None,
        now: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        wanted = validate_limit(limit or 1000)
        mt5 = self.connect()
        self._limiter.wait()
        broker_symbol, inverted = self._resolve_symbol(mt5, symbol)
        timeframe_constant = self._timeframe(mt5, timeframe)

        rates = mt5.copy_rates_from_pos(broker_symbol, timeframe_constant, 0, wanted)
        if rates is None or len(rates) == 0:
            raise DataError(
                f"MetaTrader 5 returned no rates for {broker_symbol} {timeframe}: "
                f"{mt5.last_error()}"
            )

        volume_field = _VOLUME_FIELDS[self._volume_mode]
        records = [
            {
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row[volume_field]),
            }
            for row in rates
        ]
        timestamps = [int(row["time"]) for row in rates]
        frame = finalize_frame(
            records, timestamps, symbol, timeframe, now=now, timestamp_unit="s"
        )
        if frame.empty:
            raise DataError(
                f"MetaTrader 5 returned only forming bars for {broker_symbol} {timeframe}"
            )
        if inverted:
            frame = invert_frame(frame)
        if (frame["volume"] == 0).all():
            LOGGER.warning(
                "%s %s: every bar has zero %s (this broker may not report it)",
                broker_symbol, timeframe, volume_field,
            )
        return frame.iloc[-wanted:]


def _account_number(mt5: Any) -> Any:
    try:
        info = mt5.account_info()
        return getattr(info, "login", "?") if info else "?"
    except Exception:  # noqa: BLE001 - account info must never break a fetch
        return "?"


def available_symbols(mt5: Any | None = None) -> list[str]:
    """Helper for setup diagnostics: every symbol the terminal exposes."""
    source = Mt5Source({}, mt5=mt5)
    module = source.connect()
    info = module.symbols_get() or []
    return sorted(str(s.name) for s in info)
