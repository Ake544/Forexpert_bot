"""CLI tests: argument handling, output formatting, and command dispatch.

Nothing here touches the network or the SQLite store — the sources and the
runner are replaced with fakes, so `forexpert check` can be tested offline.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from forexpert import cli
from forexpert.runner import SymbolOutcome

from test_backtest import synthetic_candles


class FakeSource:
    def __init__(self, frame):  # noqa: ANN001 - the frame is a test fixture
        self._frame = frame

    def fetch(self, symbol, timeframe, limit=None, now=None):  # noqa: ANN001
        return self._frame.iloc[: int(limit or len(self._frame))]


@pytest.fixture
def offline_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = synthetic_candles()
    monkeypatch.setattr(
        cli, "build_sources", lambda data: {"mt5": FakeSource(frame), "binance": FakeSource(frame), "yfinance": FakeSource(frame)}
    )


def test_no_subcommand_means_run() -> None:
    args = cli.build_parser().parse_args([])
    assert args.command is None
    assert cli.resolve_command(args) == "run"
    assert args.once is False
    assert args.max_passes is None


def test_backtest_flags_parse() -> None:
    args = cli.build_parser().parse_args(
        ["backtest", "--symbol", "EURCHF", "--symbol", "AUDJPY",
         "--timeframe", "4h", "--bars", "500", "--max-hold", "12", "--json"]
    )
    assert args.command == "backtest"
    assert args.symbol == ["EURCHF", "AUDJPY"]
    assert args.timeframe == "4h"
    assert args.bars == 500
    assert args.max_hold == 12
    assert args.json is True


def test_check_prints_a_health_table(capsys: pytest.CaptureFixture, offline_sources) -> None:
    code = cli.main(["check", "--bars", "300"])
    out = capsys.readouterr().out

    assert code == 0
    assert "SYMBOL" in out and "VOLUME" in out and "VWAP" in out
    assert "symbols healthy" in out
    assert "  yes " in out  # volume present on every row


def test_check_fails_when_a_source_is_missing(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "build_sources", lambda data: {})
    code = cli.main(["check", "--bars", "300"])
    out = capsys.readouterr().out

    assert code == 1
    assert "no candle source" in out


def test_backtest_json_is_machine_readable(capsys, offline_sources) -> None:
    code = cli.main(["backtest", "--symbol", "EURCHF", "--bars", "300", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert len(payload["symbols"]) == 1
    assert payload["symbols"][0]["symbol"] == "EURCHF"
    assert payload["total"]["symbols"] == 1
    assert {"signals", "closed", "win_rate", "total_r"} <= payload["total"].keys()


def test_backtest_spread_flag_reduces_total_r(capsys, offline_sources) -> None:
    base_code = cli.main(["backtest", "--symbol", "EURCHF", "--bars", "600", "--json"])
    base = json.loads(capsys.readouterr().out)
    assert base_code == 0 and base["total"]["signals"] > 0

    code = cli.main(
        ["backtest", "--symbol", "EURCHF", "--bars", "600", "--json",
         "--spread", "0.0005"]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["costs"]["spread"] == 0.0005
    assert payload["total"]["signals"] == base["total"]["signals"]
    assert payload["total"]["total_r"] < base["total"]["total_r"]


def test_archive_writes_a_replayable_csv(tmp_path, capsys, offline_sources) -> None:
    from forexpert.data.csv_source import CsvSource

    csv_dir = tmp_path / "csv"
    path = _write_config(
        tmp_path,
        f"data:\n  csv:\n    directory: {csv_dir.as_posix()}\n"
        "symbols:\n"
        "  - {symbol: EURCHF, timeframe: 4h, provider: mt5, profile: default}\n",
    )
    code = cli.main(["-c", path, "archive", "--bars", "50"])
    out = capsys.readouterr().out

    assert code == 0
    archived = csv_dir / "EURCHF_4h.csv"
    assert archived.is_file()
    assert archived.read_text(encoding="utf-8").splitlines()[0] == (
        "time,open,high,low,close,volume"
    )
    assert "archived" in out

    reloaded = CsvSource({}, root=csv_dir).fetch("EURCHF", "4h", 50)
    assert len(reloaded) == 50
    assert list(reloaded.columns) == ["open", "high", "low", "close", "volume"]


def test_explicit_symbol_selects_a_disabled_pair() -> None:
    """An explicit --symbol reaches disabled pairs; the default set does not."""
    config = cli.load_config()
    disabled = next(s for s in config.symbols if not s.enabled)

    chosen = cli._select(config, SimpleNamespace(symbol=[disabled.symbol], timeframe=None))
    assert any(s.symbol == disabled.symbol and not s.enabled for s in chosen)
    assert disabled not in config.enabled_symbols()


def test_backtest_with_no_matching_symbol_exits_2(capsys) -> None:
    code = cli.main(["backtest", "--symbol", "NOTAPAIR"])
    assert code == 2
    assert "no symbols matched" in capsys.readouterr().out


def test_run_once_reports_outcomes_and_exit_codes(monkeypatch, capsys) -> None:
    class FakeRunner:
        fail = False

        def __init__(self, config):  # noqa: ANN001
            self.config = config

        def run_once(self):
            outcome = SymbolOutcome("EURCHF", "4h", bars_processed=1)
            if self.fail:
                outcome.error = "provider exploded"
            return [outcome]

    monkeypatch.setattr(cli, "Runner", FakeRunner)

    assert cli.main(["run", "--once"]) == 0
    assert "EURCHF" in capsys.readouterr().out

    FakeRunner.fail = True
    assert cli.main(["run", "--once"]) == 1
    assert "ERROR provider exploded" in capsys.readouterr().out


def test_print_table_handles_empty_input(capsys) -> None:
    cli._print_table(["A", "B"], [])
    assert "nothing to show" in capsys.readouterr().out


def _write_config(tmp_path, body: str) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_doctor_passes_on_the_real_config(capsys) -> None:
    code = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "config" in out and "PASS" in out
    assert "failure(s)" in out


def test_doctor_flags_a_missing_csv_fixture(tmp_path, capsys) -> None:
    csv_dir = tmp_path / "csv"
    path = _write_config(
        tmp_path,
        "data:\n"
        f"  csv:\n    directory: {csv_dir.as_posix()}\n"
        "symbols:\n"
        "  - {symbol: FOO, timeframe: 4h, provider: csv, profile: default}\n",
    )
    code = cli.main(["-c", path, "doctor"])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out
    assert "FOO_4h.csv" in out


def test_doctor_warns_but_passes_without_a_notifier(tmp_path, capsys) -> None:
    path = _write_config(
        tmp_path,
        "symbols:\n"
        "  - {symbol: EURUSD, timeframe: 4h, provider: yfinance, profile: default}\n",
    )
    code = cli.main(["-c", path, "doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "WARN" in out
    assert "no notifier enabled" in out


def test_doctor_passes_with_a_free_lock_path(tmp_path, capsys) -> None:
    db = tmp_path / "f.sqlite"
    path = _write_config(
        tmp_path,
        f"runtime:\n  db_path: {db.as_posix()}\n"
        "symbols:\n"
        "  - {symbol: EURUSD, timeframe: 4h, provider: yfinance, profile: default}\n",
    )
    code = cli.main(["-c", path, "doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "lock" in out and "PASS" in out


def test_doctor_warns_when_another_instance_holds_the_lock(tmp_path, capsys) -> None:
    from forexpert.lock import SingleInstance

    db = tmp_path / "f.sqlite"
    path = _write_config(
        tmp_path,
        f"runtime:\n  db_path: {db.as_posix()}\n"
        "symbols:\n"
        "  - {symbol: EURUSD, timeframe: 4h, provider: yfinance, profile: default}\n",
    )
    holder = SingleInstance(db.with_suffix(".lock"))
    assert holder.acquire() is True
    try:
        code = cli.main(["-c", path, "doctor"])
    finally:
        holder.release()

    out = capsys.readouterr().out
    assert code == 0  # a running instance is a warning, not a failed preflight
    assert "WARN" in out
    assert "another forexpert run" in out


def test_run_refuses_when_another_instance_holds_the_lock(tmp_path, capsys) -> None:
    from forexpert.lock import SingleInstance

    db = tmp_path / "f.sqlite"
    path = _write_config(
        tmp_path,
        f"runtime:\n  db_path: {db.as_posix()}\n"
        "symbols:\n"
        "  - {symbol: EURUSD, timeframe: 4h, provider: mt5, profile: default}\n",
    )
    holder = SingleInstance(db.with_suffix(".lock"))
    assert holder.acquire() is True
    try:
        code = cli.main(["-c", path, "run", "--once"])
    finally:
        holder.release()

    out = capsys.readouterr().out
    assert code == 1
    assert "already active" in out
