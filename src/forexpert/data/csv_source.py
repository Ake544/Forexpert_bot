"""Offline CSV candle source, for backtests and for replaying a saved history.

Expected layout (``data.csv.directory`` from config): ``<SYMBOL>_<timeframe>.csv``
with a timestamp column plus open/high/low/close/volume. Timestamps without an
offset are treated as UTC, matching every other component in the project.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .base import CandleSource, DataError, finalize_frame, validate_limit

LOGGER = logging.getLogger(__name__)


class CsvSource:
    """Reads candles from local CSV files instead of a network API."""

    name = "csv"

    def __init__(self, settings: dict[str, Any], root: Path | str | None = None) -> None:
        self._directory = Path(root or settings.get("directory", "data/csv"))
        self._time_column = str(settings.get("timestamp_column", "time"))
        self._time_format = settings.get("timestamp_format") or None

    def path_for(self, symbol: str, timeframe: str) -> Path:
        return self._directory / f"{symbol.upper()}_{timeframe}.csv"

    def fetch(
        self, symbol: str, timeframe: str, limit: int | None = None, now: pd.Timestamp | None = None
    ) -> pd.DataFrame:
        wanted = validate_limit(limit or 10_000)
        path = self.path_for(symbol, timeframe)
        if not path.is_file():
            raise DataError(f"CSV file not found: {path}")
        raw = pd.read_csv(path)
        if self._time_column not in raw.columns:
            raise DataError(
                f"{path} has no '{self._time_column}' column "
                f"(data.csv.timestamp_column); found {list(raw.columns)}"
            )
        timestamps = pd.to_datetime(raw[self._time_column], format=self._time_format, utc=True)
        records = raw.drop(columns=[self._time_column]).to_dict(orient="records")
        frame = finalize_frame(records, list(timestamps), symbol, timeframe, now=now)
        return frame.iloc[-wanted:]