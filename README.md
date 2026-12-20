# Forexpert

Rule-based signal engine that watches TradingView-derived indicators over **closed candles only** and emits Discord/Telegram alerts when a three-candle setup completes and price touches the reference level.

Alert-only — it never places an order. Execution is deliberately out of scope.

## Quick start

### 1. Install

```powershell
git clone https://github.com/Ake544/Forexpert_bot.git
cd Forexpert_bot

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

### 2. Configure secrets

```powershell
copy config\.env.example config\.env
notepad config\.env
```

`config\.env` is **git-ignored** — never committed:

```
MT5_LOGIN=your_demo_login
MT5_PASSWORD=your_demo_password
MT5_SERVER=MetaQuotes-Demo
DISCORD_WEBHOOK_URL=your_webhook_url
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
```

Edit `config/config.yaml` — point `mt5.terminal_path` at your installed `terminal64.exe`:

```yaml
mt5:
  terminal_path: "C:\Program Files\MetaTrader 5\terminal64.exe"
  login: ${MT5_LOGIN}
  password: ${MT5_PASSWORD}
  server: ${MT5_SERVER}
```

### 3. Preflight

```powershell
python -m forexpert doctor   # all checks PASS
python -m forexpert check    # every symbol healthy, volume yes
```

### 4. Run

```powershell
# one pass (smoke test — sends startup alert)
python -m forexpert run --once

# live loop (wakes at each candle close)
python -m forexpert run
```

MetaTrader 5 must be running (logged into the demo account) while `forexpert run` is active.

## Commands

| Command | Purpose |
|---|---|
| `forexpert run` | Live loop: fetch → indicators → state machines → journal → notify (`--once`, `--max-passes N`) |
| `forexpert check` | Read-only health: bars, volume, VWAP, ATR for every symbol |
| `forexpert doctor` | Environment preflight: config, dependencies, paths, lock, CSV fixtures, notifier |
| `forexpert backtest` | Replay history through the live pipeline (`--symbol`, `--timeframe`, `--start`, `--end`, `--spread`, `--slippage`, `--commission`, `--json`) |
| `forexpert archive` | Dump provider history to `data/csv/` for offline replay |

## Key behaviors

- **Closed bars only** — the forming bar is dropped at the source boundary
- **Single-instance lock** — `data/forexpert.lock` prevents two `run` processes from driving the same state
- **Atomic signal dedupe** — `signal_id = sha1(symbol\|timeframe\|direction\|bar_time)[:16]`; SQLite `INSERT OR IGNORE` means duplicates never notify, even across restarts
- **Clean shutdown** — Ctrl+C saves state and exits 0
- **Rotating logs** — `logs/forexpert.log` (`runtime.log_max_bytes`, `runtime.log_backup_count`)
- **No port opened** — outbound Discord/Telegram webhooks only

## Windows scheduled task (optional)

```powershell
# register at logon, one instance, auto-restart on crash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_task.ps1

# remove
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\uninstall_task.ps1
```

## Testing

```powershell
python -m pytest -q                              # all tests (no network)
python -m pytest -q -W error::DeprecationWarning # strict
```

294 tests pass.

## Repository layout

See `arch.md` for the full architecture, decision log, backtest results, and open items.

## Security

- `config/.env` and `data/` are git-ignored — only `.env.example` is committed
- Secrets use `${ENV_VAR}` indirection; nothing is hardcoded
- Read-only broker access (investor password) — no execution credentials exist
