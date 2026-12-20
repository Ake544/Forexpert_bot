# Forexpert — System Architecture

Rule-based signal engine that watches a fixed set of (symbol, timeframe) pairs,
runs a TradingView-derived indicator stack over **closed candles only**, and
emits an alert — entry, stop loss, take profit, risk-reward and risk-sized lot —
when a three-candle setup completes and price touches the reference level.

The system **never places an order**. It produces a journal record and a
notification; execution is deliberately out of scope for now.

---

## 1. High-level pipeline

```
                       ┌──────────────────────────────────────────────────────┐
   provider APIs ───►  │  data/                                               │
   (Twelve Data,        │    DukascopySource / TwelveDataSource /             │
    Binance, Dukascopy, │    BinanceSource / CsvSource                        │
    local CSV)          │    • decode → canonical UTC frame                   │
                       │    • drop the forming bar                           │
                       │    • shared rate limiter + retry/backoff            │
                       └───────────────┬──────────────────────────────────────┘
                                       │  pd.DataFrame[open,high,low,close,volume]
                                       │  DatetimeIndex name='time', tz=UTC
                       ┌───────────────▼──────────────────────────────────────┐
                       │  store/sqlite_store                                 │
                       │    upsert_candles() → data/forexpert.sqlite         │
                       └───────────────┬──────────────────────────────────────┘
                                       │  replayable history
                       ┌───────────────▼──────────────────────────────────────┐
                       │  indicators/compute                                 │
                       │    ml_vwap → trend_meter → vslrt → atr → level       │
                       │    compute_indicators(frame) → IndicatorFrame        │
                       │    snapshot(frame)          → Snapshot (last bar)    │
                       └───────────────┬──────────────────────────────────────┘
                                       │  BarInput (tri-state booleans)
                      ┌────────────────┴────────────────┐
                      ▼                                 ▼
             StrategyMachine("buy")            StrategyMachine("sell")
             IDLE → CANDLE1_OK →               same states, mirrored
             CANDLE2_OK → WAITING_TOUCH
             → COOLDOWN → IDLE
                      │                                 │
                      └────────────────┬────────────────┘
                                       │  TradeSignal (deterministic signal_id)
                       ┌───────────────▼──────────────────────────────────────┐
                       │  store.record_signal()  ← cross-restart dedupe      │
                       │  journal.append()       ← data/journal.jsonl        │
                       │  notifier.send()        ← Telegram / Discord        │
                       └──────────────────────────────────────────────────────┘
```

One **runner loop** drives all symbols. Each (symbol, timeframe) owns its own
`StrategyMachine` pair and its own persisted `SetupState`.

---

## 2. Repository layout

```
Forexpert/
├── config/
│   ├── config.yaml          # every tunable; ${ENV_VAR} secret references
│   ├── .env.example         # secret template, committed
│   └── .env                 # real secrets, git-ignored
├── data/
│   ├── forexpert.sqlite     # candles + state + signals + processed bars
│   ├── journal.jsonl        # append-only signal audit log
│   └── csv/                 # offline candle dumps for backtests
├── src/forexpert/
│   ├── settings.py          # YAML + env loading, typed frozen params
│   ├── cli.py               # `forexpert run|check|backtest|archive|doctor`
│   ├── __main__.py          # python -m forexpert
│   ├── runner.py            # the live loop (fetch→indicators→machines→notify)
│   ├── journal.py           # append-only JSONL decision log
│   ├── lock.py              # OS-level single-instance guard for `forexpert run`
│   ├── data/                # candle sources (provider adapters)
│   ├── indicators/          # Pine → numpy/pandas ports
│   ├── strategy/            # the state machine
│   ├── risk/                # ATR levels + position sizing
│   ├── store/               # SQLite persistence
│   ├── notify/              # Telegram / Discord / fan-out
│   └── backtest/            # signal replay + fill simulation
├── tests/
│   ├── test_*.py            # deterministic unit tests, no network
│   └── parity/              # TradingView reference-value tests
│       ├── reference_values.yaml
│       └── test_parity.py
├── scripts/                 # Windows scheduled-task install/run/uninstall
├── Indicators.txt           # original Pine sources (the spec)
└── trading strategy.docx    # the rule document this implements
```

---

## 3. Modules

### 3.1 `settings.py` — configuration

* Every tunable lives in `config/config.yaml`. Secrets never do.
* `${TWELVE_DATA_API_KEY}`-style references are expanded recursively after
  `config/.env` is loaded into `os.environ` (`os.environ.setdefault`, so a real
  environment variable always wins over the file).
* `no python-dotenv` dependency — `load_dotenv()` is ~20 lines and ships with us.
* Profiles support **one-level** `extends:` inheritance (`default` → `ml350`,
  `tm_sma200`); an unknown key in a dataclass section is a `ConfigError`, so a
  typo in config can never be silently ignored.
* Output: `AppConfig` with typed frozen dataclasses (`StrategyParams`,
  `RiskParams`, `IndicatorParams`, `NotifierParams`) and
  `SymbolConfig` per monitored pair.

**Design rule:** no module constructs its own configuration; everything is
injected from `AppConfig`, which keeps tests independent of the real config file.

### 3.2 `data/` — candle sources

| Source | URL / file | Volume | Auth |
|---|---|---|---|
| `TwelveDataSource` | `/time_series` | **null for spot FX** | `TWELVE_DATA_API_KEY` |
| `Mt5Source` | local terminal via `copy_rates_from_pos` | broker **tick volume** | terminal session (`MT5_*`) |
| `BinanceSource` | `/api/v3/klines` | real | none (public) |
| `DukascopySource` | `datafeed…/{Y}/{MM0}/{DD}/{HH}h_ticks.bi5` | tick count | none (currently unreachable) |
| `CsvSource` | `data/csv/{SYMBOL}_{tf}.csv` | whatever is in the file | none |

All five satisfy the same `CandleSource` protocol and return one canonical frame:

* `DatetimeIndex` named `time`, **tz-aware UTC**, strictly increasing, no duplicates
* columns `open, high, low, close, volume`, all numeric
* **only closed bars** — `drop_forming_bars()` removes any bar whose
  `open + timeframe_duration > now`, so no provider-specific "is the market
  open?" logic is needed
* unsupported rows fail loudly (`DataError`) instead of being silently coerced

Cross-cutting concerns live in `base.py`:

* `RateLimiter` — thread-safe spacing limiter, one instance **shared per
  provider** so 19 symbols cannot burst a 8/min quota.
* `finalize_frame()` — sort, dedupe, drop the forming bar, coerce dtypes;
  accepts `timestamp_unit` because Binance sends epoch **milliseconds** while
  the others send ISO strings.
* Retries use exponential backoff and honour `Retry-After`.

**Provider-specific gotchas encoded in the code:**

* Twelve Data returns values **newest-first**, wants `timezone=UTC` (otherwise
  daily bars land on the wrong UTC day), reports errors as HTTP 200 with
  `{"status":"error"}`, and is included **with** the forming bar.
* Binance klines are 12-element arrays at fixed offsets; the last one is always
  the forming bar.
* Dukascopy records are LZMA-compressed `>IIIff` structs (20 bytes) whose price
  is `value / 1000` and whose offset is **milliseconds since the containing
  hour**, not an epoch. Month in the URL path is **zero-based**.
* MT5 rates are a structured NumPy array (`time,open,high,low,close,tick_volume,
  real_volume,spread`) with `time` in **epoch seconds**; `copy_rates_from_pos`
  includes the forming bar, the terminal must be initialized **once** per
  process (one shared source instance), brokers rename symbols (`symbol_suffix`),
  and the terminal has no 2h/6h/12h-free guarantee — unsupported timeframes are
  rejected rather than rounded.

#### FX volume: MetaTrader 5 (resolved and live-verified)

Spot FX has no centralized volume: Twelve Data returns `null` for every pair,
which would disable the volume-weighted ML VWAP bands on 18 of 19 symbols.
Three routes were tried:

| Option | Result |
|---|---|
| Dukascopy tick volume | unreachable — `datafeed` 503/429/timeouts, `datafeed2`/`.eu` do not resolve (0/8 requests) |
| Finnhub `forex/candle` | key valid (`/quote`, `/search`, `/forex/symbol` → 200) but **every `/candle` endpoint returns 403** — historical candles are paid-only |
| **MetaTrader 5** | **chosen and verified live** |

`Mt5Source` reads the local terminal over IPC (no API quota): `tick_volume`
per bar — the same quantity TradingView's FX charts display — with
`real_volume` selectable. Live verification against the terminal: 17 of 17
configured symbol/timeframe pairs returned 998–999 bars with **non-zero
volume on every bar**, and ML VWAP + ATR computed for all of them.

Two broker realities are handled in code:

* **Missing crosses** — MetaQuotes quotes `GBPAUD`/`EURAUD` but not the
  mirrors `AUDGBP`/`AUDEUR`. `_resolve_symbol()` falls back to the inverse
  pair and `invert_frame()` flips it (prices `1/x`, `high`/`low` swapped,
  volume unchanged), so the configured symbols stay as the strategy defines.
* **Depth** — the demo feed serves ~3000 4h bars (from 2024-10) and ~3000
  daily bars (from 2015), far beyond the 1000 bars the indicators need.

### 3.3 `indicators/` — the indicator stack

| Module | Origin | Produces |
|---|---|---|
| `ml_vwap.py` | "VWAP Bands with ML [CryptoSea]" | reference level, banded ML line, `vwap_bull` |
| `trend_meter.py` | "Trend meter by Lij_MC" | `trend_bull` in four modes: `crossover`, `slow_direction`, `three_meters`, `three_meters_ma` |
| `vslrt.py` | "Volume-Supported Linear Regression Trend" (LonesomeTheBlue) | `vslrt_bull`, `vslrt_long_line` |
| `atr_nnfx.py` | "NNFX ATR" (sueun123) | ATR via RMA/SMMA, used for SL/TP distance |
| `pine_math.py` | — | shared Pine helpers (`truncate`, …) |
| `kro.py` | QuantraSystems "DynamicFunctions" (v3) + KRO overlay | `wave`, inner/outer SD bands, `kro_bottom_touch` / `kro_top_touch` |

`compute.py` is the aggregate entry point:

```python
indicators = compute_indicators(frame, params, touch_line=cfg.strategy.touch_line)
snap       = snapshot(indicators)     # values of the single most recent CLOSED bar
```

`validate_candles()` enforces the OHLCV contract at the boundary (sorted,
tz-aware, `high >= max(open,close) >= min(open,close) >= low`, no null volume).
`IndicatorFrame.level_frame()` exposes the exact column names the state machine
reads: `open high low close level vwap_bull trend_bull vslrt_bull vslrt_long_line atr`.

**KRO is ported** from the `DynamicFunctions` v3 library (`kernelRegression`,
`waveCalculation`, `stdv_bands`). The Pine descales each kernel regression, so
the contribution to `AV` is `kr * mintick` (~1e-8 for FX); the bands are
therefore `SMA(AV, 150) ± 3·Stdev(AV, 150)` to numerical precision. The strategy
touch is the **outer** lower/upper band. With the specified VWAP-touch entry the
KRO branch rarely coincides (the 3σ band sits well below the VWAP), so it adds
only a handful of signals — the doc's "KRO Retest Entry" rows need a different
entry rule (retest of the KRO line), which is not specified in the docx.

### 3.4 `strategy/` — the state machine

`machine.py` implements one `StrategyMachine` per
`(symbol, timeframe, direction)`:

```
IDLE ──close beyond level──► CANDLE1_OK ──open AND close beyond level──► CANDLE2_OK
                                                                            │
                                          ◄── price touches the level ──────┘
                                          ▼
                             WAITING_TOUCH ──signal──► COOLDOWN ──N bars──► IDLE
```

* **Candle 1**: close strictly beyond the level (the wick alone is not enough).
* **Candle 2**: must be the *immediately following* bar and must **open and
  close** beyond the level. Failure resets, with an optional `reseed`.
* **Entry window**: the earliest entry candle is the bar after candle 2; the
  setup dies after `expiry_bars` bars, or immediately when a bar closes on the
  wrong side of the level (`expire_on_wrong_side_close`).
* **Touch**: `low <= level <= high` (`touch_definition: wick`) or the close test.
* **Entry price**: `entry_price: level` (the config default) places a limit at the
  touched line; `close` enters at the touch candle's close. The strategy spec
  ("entry when price touches the VWAP line") uses the level, and the difference is
  material: over 10k bars the close entry was −152R, the level entry +268R.
* **Filters**: `filters_on_entry_bar: true` requires VWAP + Trend Meter to agree
  with the traded direction (bullish for buys, bearish for sells) *on the touch
  bar*; `false` makes them sticky — latched at any point from candle 1 onward.
* **Confirmation**: VSLRT above zero, or a KRO outer-band touch. None ⇒ no signal.
* **Cooldown**: `cooldown_bars` bars are swallowed after a signal so one setup
  cannot re-fire.
* **Per-symbol overrides**: any `strategy:` key can be replaced inline on a
  symbol entry (`strategy: {touch_line: ml_output}`), merged over the global
  `strategy:` section. The runner, backtester and `tools/inspect_indicators.py`
  all read `symbol.strategy`, so a "VWAP w ML" pair can run beside `vwap` pairs.

**Correctness invariants**

1. **Fail-closed.** A `None` indicator state means "not ready" and is never
   treated as `False`. Missing level, missing ATR or unknown filter state block
   the signal (`reject_reason` is set to a machine-readable string).
2. **Monotonic bars.** Feeding the same or an earlier bar raises `BarOrderError`.
3. **Deterministic identity.** `signal_id = sha1(symbol|tf|direction|bar_time)[:16]`
   — recomputed from the bar itself, so dedupe survives a process restart.
4. **Bar distance is counted, never derived from wall time** —
   `bars_from_candle1 = state.bars_seen - state.candle1_seen`. Inferring
   duration from timestamps would break across weekends, gaps and backfills.
5. **Tri-state booleans** (`True`/`False`/`None`) propagate from indicators to
   `BarInput`, so a warming-up VWAP can never masquerade as a valid short.

State (`SetupState`) is a plain dataclass with `to_dict()`/`from_dict()` so it
can be persisted per key `symbol:timeframe:direction` and restored on boot.

### 3.5 `risk/levels.py` — levels and sizing

```python
levels = build_levels(entry, atr, direction, sl_multiplier=1.5, tp_multiplier=2.25)
lots    = position_size(levels, risk)
```

* SL distance = `atr * sl_multiplier`, TP distance = `atr * tp_multiplier`
  (1.5R/2.25R → RR ≈ 1.5). Non-positive ATR raises instead of producing a
  zero-distance stop.
* `sl_distance`/`tp_distance` are **price** units; a lot costs
  `sl_distance * assumed_contract_size` currency.
* Sizing risks `risk_percent_per_trade` of the balance, then rounds **down** to
  `lot_step`. If the result is below `min_lot` the size is `0.0` (skip the
  trade) rather than rounding **up** to `min_lot`, which would breach the risk
  budget. Upper bound is `max_lot`.

### 3.6 `store/sqlite_store.py` — persistence

SQLite in WAL mode. Tables:

| Table | Purpose |
|---|---|
| `candles` | OHLCV history, PK `(symbol, timeframe, open_time)` — upsert, idempotent |
| `strategy_state` | serialized `SetupState` per key, survives restart |
| `signals` | PK `signal_id` → `INSERT OR IGNORE`, cross-process dedupe |
| `processed_bars` | bars already fed to the machine → ingestion idempotency |

* `unprocessed_bars(symbol, timeframe, since)` gives the restart catch-up list
  (`runtime.max_catchup_bars` bounds it).
* `InMemoryStateStore` implements the same protocol for tests and ephemeral runs.
* Timestamps are stored as **UTC epoch seconds**; `from_epoch()` always
  re-localizes to UTC.

### 3.7 Runtime components

All of these are implemented and tested; §9 records the verification.

| Module | Responsibility |
|---|---|
| `runner.py` | wake schedule around candle close, load state, replay catch-up bars, feed both machines, persist, journal, notify, alert on stale data / errors |
| `journal.py` | append-only JSONL audit trail of every decision (signals *and* rejections) for later analysis |
| `notify/` | `TelegramNotifier` / `DiscordNotifier` with retry + backoff, deduped by `signal_id` |
| `backtest/` | replay a cached candle history through the same machine, report equity/results — the machine is already pure, so this is mostly plumbing |
| `lock.py` | cross-process advisory lock (`msvcrt` on Windows, `fcntl` on POSIX) so a second `forexpert run` cannot drive the same state; the kernel releases it if the process dies |
| `tools/inspect_indicators.py` | already present: dumps indicator columns for a symbol |

---

## 4. Runtime behaviour (target design)

1. **Boot** — load config, open SQLite, rebuild each `SetupState`.
2. **Catch-up** — `last_processed_time()` → replay up to `max_catchup_bars`
   missing closed bars (bounded so a long outage cannot stall startup).
3. **Steady state** — wake `wake_delay_seconds` after each expected candle
   close; fetch → upsert → recompute → feed machines.
4. **On signal** — `record_signal()` (ignored if it already exists), append to
   the journal, notify, log. A signal produced while replaying catch-up bars is
   still recorded and journalled, but **not notified**: its entry bar is already
   history, so alerting would be misleading.
5. **Alerts** — stale data (`alerts.stale_data_bars`), errors with a
   `error_cooldown_minutes` throttle, optional startup notice.
6. **Unconfirmed live touch** — while waiting for the next close, `run` checks
   every `alerts.live_touch_seconds` (default 60) whether price is touching a
   setup's level. It sends an `UNCONFIRMED` alert, journals `live_touch`, never
   writes to `signals`, and never suppresses the confirmed signal at the close.

Failures are isolated per symbol: one symbol erroring must not stop the others.

### 4.1 Running it in production

| Concern | How it is handled |
|---|---|
| Preflight | `forexpert doctor` — config, provider dependencies (`requests` / `MetaTrader5`), writable db/journal/lock paths, lock contention, CSV fixtures, notifier. Exit 1 on any FAIL, 0 with warnings. |
| Read-only health | `forexpert check` fetches every enabled symbol and reports bars, volume, VWAP, ATR |
| Long-running | `forexpert run` loops to the next candle close; schedule it once at boot (Windows Task Scheduler "At log on", or a service wrapper). No cron-per-bar needed. |
| Single instance | `forexpert run` takes an OS-level lock at `runtime.lock_path` (default: the database path with a `.lock` suffix). A second copy prints a notice and exits 1; `forexpert doctor` reports the lock as WARN when another run holds it. The kernel drops the lock on a crash, so no stale lock survives. `scripts/install_task.ps1` also registers the task with `IgnoreNew`. |
| History archive | `forexpert archive` dumps each symbol's full provider history to `data/csv/{SYMBOL}_{tf}.csv` in exactly the `CsvSource` layout. Schedule it (e.g. nightly) so a broker-side trim cannot lose history. |
| Feed trimming | `runner` compares the provider's oldest bar with the oldest bar in SQLite; a coverage retreat appends `history_trimmed` to the journal, notifies once per `error_cooldown_minutes`, and points at `forexpert archive`. |
| Shutdown | `Ctrl+C` (or a service stop) is a clean stop: state is saved, `run_forever` returns the last pass, exit 0 |
| Logs | console by default; set `runtime.log_file` for a rotating file (`log_max_bytes`, `log_backup_count`) |
| Keep-alive | MT5 needs the terminal running; a fetch failure alerts once per `error_cooldown_minutes` instead of failing the pass |
| Weekend | FX is shut from Friday evening to Sunday evening, so a Friday close seen on Saturday/Sunday is not "stale". Set `alerts.ignore_weekend_stale: false` to alert anyway. |

---

## 5. Correctness principles

* **Closed bars only** — the forming bar is removed at the source boundary;
  otherwise indicators would read forward-looking data and signals would
  evaporate when the bar settled.
* **Idempotency** — candles, signals and processed bars are all keyed and
  upserted, so a crash-restart re-ingests nothing.
* **Fail closed** — unknown/unready indicator state blocks a signal; there is no
  permissive default.
* **UTC everywhere** — naive timestamps are rejected at boundaries.
* **No secrets in code or config** — `${VAR}` indirection only.
* **Determinism over convenience** — bar counts counted, signal ids hashed from
  content, lot sizes rounded down.

---

## 6. Testing strategy

| Layer | Approach |
|---|---|
| Indicators | fixed input series with hand-computed expectations |
| State machine | `conftest.make_bar()` builds deterministic candles around a 100.0 level; sequences cover valid/invalid/expiry/cooldown/sticky/confirmations |
| Risk | sizing and rounding rules, incl. the `min_lot` skip |
| Data layer | fake HTTP sessions and synthetic LZMA payloads — **no network in the suite** |
| Parity | `tests/parity/reference_values.yaml` holds values transcribed from TradingView (3 BTCUSDT 1D + 5 BTCUSDT 4H cases, 3 of them mid-session); `parity_dumper.pine` recomputes all four indicators on the TV chart |
| End-to-end | backtest over cached candles (planned) |

Run with `python -m pytest`.

---

## 7. Security

* `config/.env` and `data/` are git-ignored; only `.env.example` is committed.
* `settings.load_dotenv()` writes to `os.environ` with `setdefault`, so a genuine
  env var (CI, container) always wins over the file.
* URLs containing `apikey` are logged with the key stripped.
* The system is read-only with respect to broker accounts — no credential for
  execution exists.

---

## 8. Key configuration reference

| Key | Meaning |
|---|---|
| `runtime.db_path` | SQLite location |
| `runtime.lock_path` | single-instance lock for `forexpert run` (default `<db_path>` with `.lock`) |
| `runtime.max_catchup_bars` | bounded restart replay |
| `data.volume_policy` | `strict` = never compute VWAP without volume |
| `strategy.touch_definition` | `wick` \| `close` |
| `strategy.directions` | `both` \| `buy` \| `sell` — which side of the setup to trade |
| `alerts.stale_data_bars` | bars without a new candle before a stale alert (0 disables) |
| `alerts.ignore_weekend_stale` | don't flag a Friday close as stale on Saturday/Sunday (default `true`) |
| `alerts.live_touch_seconds` | unconfirmed touch checks while waiting for the close (0 = off) |
| `alerts.live_touch_cooldown_minutes` | throttle repeat `UNCONFIRMED` alerts for the same setup |
| `ml_vwap.session_tz` | IANA zone whose day the VWAP resets on (default `UTC`) |
| `ml_vwap.session_start_hour` | local hour the VWAP session day starts (default `0`) |
| `ml_vwap.anchor` | VWAP session width: `1D` (Pine default), `1W` or `1M`; `1W`/`1M` is what makes a daily chart's VWAP differ from the close |
| `strategy.expiry_bars` | bars beyond candle 2 before the setup dies |
| `strategy.filters_on_entry_bar` | strict-on-touch vs sticky-from-candle-1 |
| `strategy.entry_price` | `level` = limit at the touched line, `close` = touch candle close |
| `risk.risk_percent_per_trade` | risk per trade in % of balance |
| `backtest.spread` | total round-turn spread in price units (0 = price-level) |
| `backtest.slippage` | adverse price per fill |
| `backtest.commission_per_lot` | round-turn commission per lot, account currency |
| `symbols[].profile` | which indicator profile applies |
| `symbols[].strategy` | per-symbol overrides merged over the global `strategy:` section (e.g. `touch_line`) |

---

## 9. Status and open gaps

**Built and tested (294 unit tests passing):** config, all five candle sources,
all ported indicators, the state machine, risk levels, SQLite persistence, the
runtime (`runner.py` → fetch → indicators → both machines → store →
`journal.jsonl` → notifiers, with per-symbol error isolation, bounded catch-up,
stale-data alerting and cross-restart signal dedupe), the single-instance lock
(`lock.py`, wired into `run` and reported by `doctor`), the CLI
(`forexpert run|check|backtest`) and the backtester.

**Backtester** (`backtest/engine.py`) reuses the *live* pipeline — same
`compute_indicators`, same `iter_bar_inputs`, same buy/sell `StrategyMachine` —
then walks forward from each signal applying the ATR stops. Fills start on the
**bar after** the signal (the entry bar cannot stop out its own trade),
same-bar stop+target assumes the **stop** filled (worst case), and trades still
running at the end of the data are reported as `open`/`timeout` instead of being
dropped. Trading costs are opt-in (`backtest.spread` / `slippage` /
`commission_per_lot`, or the `--spread` / `--slippage` / `--commission` flags);
at the default zero the results stay price-level, so every historical number
below is a **gross** result and a broker's spread comes straight off it.
After the VWAP anchor fix the 18-pair book reported **146 signals, 41.8% win,
+6.50R**; the 8 dead 1D pairs were then disabled. The entry model was later
corrected to the strategy spec — a **limit at the touched level**, not the touch
candle's close. That is material: over **10,000 4H bars per pair** the level
entry gives **1,713 signals, 46.3% win, +268R (PF 1.29)**, versus 870 / 33.3% /
−152R for the close entry. The most recent **1,500 bars** are **243 signals,
39.1%, −5.5R**, so the edge is regime-dependent. Per pair over 10k bars: AUDJPY
+88R (55.5%), GBPJPY +43.5R, AUDCAD/AUDEUR +38.5R, EURNZD +34R, CHFJPY +20.5R,
CADCHF +16.5R, BTCUSDT +1R; AUDGBP (−5R) and EURCAD (−7.5R) are negative. The
`ml_vwap.anchor: 1W|1M` option is still the way to test the 1D rows.

**Docx reproduction (exact trader windows via `--start`):** the win rates only
line up at **1.5×ATR TP / 1.5×ATR SL (1:1)**, not the spec's 2.25/1.5 (1.5R).
CHFJPY 2024→now: **66.7%** at 1.5/1.5 vs the doc's 64%, but 51.2% at 2.25/1.5.
GBPJPY 2023-04→now: 66.4% vs 62%. AUDGBP 2023→now: 57.8% vs 60%. CADCHF 2024→now:
68.7% vs 57%. So the docx's win rates are **1:1 RR** numbers. The 1D rows also
need a **monthly VWAP anchor**: AUDNZD 1D with `anchor: 1M` gives 50.7% vs the
doc's 53% (daily anchor gives 0 signals, weekly 41.2%).

**CLI:**

| Command | What it does |
|---|---|
| `forexpert run` | live loop (`--once`, `--max-passes N`); clean stop on Ctrl+C; refuses to start when another instance holds the lock |
| `forexpert check` | read-only health table for every symbol: bars, volume, VWAP, ATR |
| `forexpert doctor` | environment preflight: config, dependencies, paths, lock, CSV fixtures, notifier |
| `forexpert backtest` | replay history (`--symbol`, `--timeframe`, `--bars`, `--start`, `--end`, `--max-hold`, `--spread`, `--slippage`, `--commission`, `--json`); `--start` filters signals but keeps warm-up bars; an explicit `--symbol` also reaches disabled pairs |
| `forexpert archive` | dump each symbol's full provider history to `data/csv/{SYMBOL}_{tf}.csv` (`--symbol`, `--timeframe`, `--bars`, `--dir`) |

**Live-verified:** FX volume (MT5, 17/17 symbol configs, volume never zero) and
the full runner loop over the (then 18-pair) book — cold start baselines exactly
one bar per symbol, a second process immediately after replays nothing and emits
no duplicate signal.

**Parity (green):** `tests/parity/` proves the ports against real TradingView
values. Chart-data export is paywalled on a free plan and only ~2 indicators fit
per chart, so `parity_dumper.pine` recomputes all four indicators in one Pine v5
script and prints a 3-row table, sampled at **fixed UTC bar-open times** (so the
output does not drift with when the chart is scrolled); its output is transcribed
into `reference_values.yaml`. TradingView serves `BTCUSDT` from Binance, so the
`BINANCE:BTCUSDT` UTC chart shares its candles with the bundled CSVs.
**8 BTCUSDT cases pass** — 3 on 1D (`BTCUSDT-1d.csv`) and 5 on 4H
(`BTCUSDT-4h.csv`), three of the 4H ones intentionally **mid-session** so the
session VWAP is a real multi-bar average rather than the close. All match to
1e-6 relative on `vwap`/`ml_output`/`vslrt_long_line`/`atr` and exactly on the
bull flags, which caught the VWAP bug below.

> The earlier mid-session 4H "mismatch" (TV vwap 83724.42 vs ours 83824.41 at
> `2026-10-12 04:00`) was a **chart-timezone artifact**: the first read was not in
> UTC, so its "04:00" label was a different UTC bar. Re-read in UTC, that same bar
> matches our `83824.41293938` exactly. No code change was needed; the parity is
> now proven on mid-session bars.

**VWAP anchor bug (found by parity, fixed):** Pine's `ta.vwap(source)` with no
anchor defaults to `timeframe.change("1D")` — a **daily session** anchor, so on a
daily chart it equals `close` (TradingView returned exactly the close where our
port returned a 9-year cumulative average ~29k against an 84k price). Our port
had anchored at the first bar of the series instead. `pine_math.session_vwap`
now resets the running sums at each **UTC** trading day (bars without datetime
information are treated as one session). Consequence: on 1D symbols `vwap_bull`
collapses to a lagged-SMA/close test and the touch line equals close; on 4h
symbols the VWAP resets daily. Known deviation: FX feeds whose daily bar opens
off midnight UTC (most brokers) would need their own session boundary, which is
now configurable per profile via `ml_vwap.session_tz` / `session_start_hour`
(e.g. TradingView's FX day starts at 17:00 `America/New_York`). Note that
`Mt5Source` returns MetaTrader's bar times as Unix seconds, so a broker's 00:00
server bar lands at 00:00 in our index — the default UTC boundary already equals
the broker day for those feeds.

**1D degeneracy (consequence of the fix, DONE):** because the session VWAP on a
daily bar *is* the close, `touch_line: vwap` makes the state machine's first
candle (`close` beyond the level) impossible — verified 0 signals over 3344
daily bars, reaching `candle2_failed` only on float noise. Switching 1D to
`ml_output` revives it barely (7 signals in 9 years vs 56 on 4H), so the strategy
is intraday-only. The 8 1D pairs are now `enabled: false` in `config.yaml`; the
monitored book is 10 4H pairs. An explicit `forexpert backtest --symbol X` still
reaches a disabled pair, so a candidate can be tested before enabling it.

**Open:**

1. **FX parity case** — the harness is apples-to-apples only when both sides read
   the *same* candles. TradingView carries `BINANCE:BTCUSDT` (which our Binance
   REST fixture matches) and `OANDA:*`, but no MetaQuotes feed, and OANDA/FXCM
   candles differ from our MT5 broker's, so a TV-vs-MT5 FX case would fail on
   candles, not on indicator maths. The concrete fix is an `OandaSource` (free
   practice API) plus an `OANDA:EURUSD` case; until then FX parity stays open.
2. **1D viability** — the cause is understood: a 1D-anchored VWAP equals the
   close on a daily chart. `ml_vwap.anchor: 1W|1M` now exists and is unit-tested,
   which makes a daily level distinct from the close. It has not been
   backtested on MT5 yet (terminal was not running), and the expected signal
   count is still low; the 8 1D pairs stay `enabled: false` until then.
3. **KRO-specific entries** — the library is ported, but "KRO Retest Entry"
   (AUDNZD 1D) needs a retest-of-the-KRO-line rule that the docx does not define.
   With the plain VWAP-touch entry, KRO only adds a few confirmations.
4. **Live FX feed stability** — MetaQuotes demo history can be trimmed by the
   broker. Mitigated: `runner` raises `history_trimmed` on a coverage retreat,
   and `forexpert archive` snapshots full history into the `CsvSource` layout.
   `DukascopySource` stays as a tested (but currently unreachable) fallback.

---

## 10. Recent fixes and deployment notes

### 10.1 Atomic signal dedupe (fixed)

`runner._handle_signal()` previously did a non-atomic `has_signal()` check → `record_signal()` → `notify()`. Two processes replaying the same bar could both pass the check and both notify. `store.record_signal()` now returns `bool` (True when newly inserted via SQLite `INSERT OR IGNORE`, which is atomic), and the runner journals/notifies only on a fresh insert. Duplicates are logged and suppressed across restarts.

### 10.2 MT5 `terminal_path` validation (fixed)

`Mt5Source.__init__()` now validates that `mt5.terminal_path` points to an existing file when configured, with a config-directed error message. `connect()` distinguishes "path configured but init failed" (check `terminal_path`) from "no terminal at all" (install MT5). Previously an empty path produced a cryptic `-10003` IPC error.

### 10.3 VPS / Linux deployment

The repo was developed and tested on Windows, where MT5 installs natively and the `MetaTrader5` Python package imports cleanly.

On a **Linux VPS**, MT5 cannot run headlessly under Wine — MetaTrader's anti-debugger detects Wine and aborts with *"A debugger has been found running in your system"*. Even if MT5 launched, `MetaTrader5` is Windows-only and won't import on Linux Python.

Options:

| Option | Notes |
|---|---|
| **Windows** (recommended) | Deploy on Windows or a Windows VPS. MT5 installs natively; `forexpert doctor`/`check`/`run` work as documented. |
| **CSV provider** | Archive MT5 history from Windows to `data/csv/{SYMBOL}_{tf}.csv` with `forexpert archive`, then point `provider: csv` on Linux. Replay only — no live updates. |
| **Twelve Data / Binance** | `twelve_data` returns null volume for spot FX (disables volume-weighted ML VWAP). `binance` works for BTCUSDT only. |

If deploying on Windows, register the live loop at logon:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_task.ps1
```

The task runs `scripts\run_forexpert.ps1`, which starts MT5 if needed, then runs `python -m forexpert run` under the single-instance lock (`IgnoreNew`).

### 10.4 Test count

294 tests pass (`python -m pytest -q -W error::DeprecationWarning`), covering config, all five candle sources, all ported indicators, the state machine, risk levels, SQLite persistence, the runner, CLI, backtester, single-instance lock, and parity against TradingView.
