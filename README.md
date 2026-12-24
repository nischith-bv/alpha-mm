# Alpha-MM v0.5.0 (v5)

A research and **paper-trading-only** crypto market-making framework for Binance USD-M Futures public market data. It combines a local L2 order book, microstructure features, a linear alpha model, an Avellaneda–Stoikov-style quoter, a latency/queue paper simulator, Parquet recording, SQLite markout analytics, a dashboard, and an optional FRED macro calendar.

> **Safety:** This repository does not place real Binance orders. The Binance integration consumes public market data; execution is simulated locally. Do not treat paper P&L as evidence of live profitability. Fees, queue position, partial fills, exchange throttles, funding, liquidation, outages, and market impact can differ materially from this simulator.

## What's changed in v0.5.0 (v5)

- **Fixed simulator errors:**
  - `apply_actions_in_wire_order: true` executes matured in-flight cancels/replaces in FIFO arrival order even when a newer quote is queued.
  - `strict_print_through_fill: true` fills resting orders when a same-side trade prints strictly through their price (clamped by the position cap).
  - `scripts/replay_backtest.py` now matches live `PaperSimConfig` parity (`80–150 ms` latency, `edge_entry_only`, `dust_notional_usd`, per-symbol overrides).
- **Per-symbol volatility reduce-only circuit breaker (`max_entry_sigma_bps_by_symbol`):** `SOL/SUI: 2.0 bps/√s`, `NEAR: 1.5 bps/√s`, with hysteresis (`0.80×`), `30s` minimum hold, fast `10s` move trigger (`40 bps`), and `0.5×` sizing/cap while active.
- **Queue-preserving resize threshold (`min_requote_qty_frac: 0.15`) & per-fill `fill_context` SQLite logging** (`role`, `sigma_bps`, `alpha_bps`, `vol_gate_active`, `fast_ret_10s_bps`, `pos_before_usd`).
- **Promoted `NEARUSDT` to live paper trading** (smaller size: `$100 / $600 cap`, `min_edge_bps: 0.5`) alongside `SOLUSDT`/`SUIUSDT`; replaced thin `APTUSDT` with 5 record-only wider-spread pairs (`LTCUSDT`, `UNIUSDT`, `DOGEUSDT`, `INJUSDT`, `WIFUSDT`).
- **Simultaneous control & pass/fail rule:** See [RESEARCH_V5.md](RESEARCH_V5.md), `config/v4_control.yaml`, and `scripts/validate_v5_oos.py` (`80/80` unit tests passing).

## What's changed in v0.4.0 (v4)

- **No-flip dust guard (`no_flip_on_reduce: true`, `dust_notional_usd: 25.0`):** Fixes the v3 dust-flip bug where `$0.60–$1.20` residual dust disabled entry guards for the next `$250` order (`44.5%` of v3's 48h live fills were flips across zero). Reducing orders are now clamped to `|position|`, and dust below `$25` is treated as flat in both `quoter.py` and `paper_sim.py`.
- **Exit mid floor & gentler skew (`exit_min_edge_bps: 0.0`, `inventory_skew_bps_at_limit: 4.0`):** Avoids giving up negative spread on reducing orders while keeping average hold times controlled.
- **Mean-reversion Ridge alpha (`ret_30s_bps`, `ret_60s_bps`):** Added trailing 30s/60s returns to `FeatureEngine`/`FEATURE_NAMES` and refit purged walk-forward Ridge on Dec 18–21 (improved `+30s` unseen Dec 22 OOS IC on both `SOLUSDT` and `SUIUSDT`).
- **Record-only wider-spread symbols (`record_only_symbols: [NEARUSDT, APTUSDT]`):** Subscribes and records L2 + `aggTrade` Parquet for wider-spread mid-caps (`NEARUSDT` ~4.79 bps, `APTUSDT` ~2.99 bps) with zero trading/risk impact for v5 research.
- **Config & deployment:** Added `config/v4.yaml`, `deploy/alpha-mm-v4.service`, and `tests/test_v4_features.py`.

## What's changed in v0.3.0 (v3)

- **Entry-only side fee floor (`enforce_side_edge_mode: entry_only`):** Clamps only inventory-increasing orders outside the fee-aware edge bound (`min_edge_bps: 2.0` + `maker_fee: 0.00020`), letting reducing orders skew freely to unwind. Fixes v2's bag-holding (40–78 min average hold times).
- **Active linear inventory skew (`inventory_skew_bps_at_limit: 6.0`):** Scales reservation skew smoothly across the per-symbol notional limit (`$1,500`).
- **Alpha-opposing entry pull (`alpha_pull_bps: 0.30`):** Pulls the entry side when short-horizon Ridge alpha opposes it by more than `0.30 bps` (never blocks reducing exits).
- **Per-symbol toxicity & reduce-only mode (`toxic_reduce_only: true`):** Calibrated `toxicity_min_trade_notional_by_symbol` (`SOLUSDT: $265k`, `SUIUSDT: $24k` vs the old flat `$25k` across a 13× liquidity gap) and switches to reduce-only during toxic flow.
- **Per-symbol Ridge alpha weights (`weights_by_symbol`):** Purged walk-forward Ridge fit on Dec 18–19 (`obi_l1`, `micro_offset_bps`, `obi_l5`; `trade_imbalance` zeroed after showing negative Ridge weight).
- **Config & deployment:** Added `config/v3.yaml`, `deploy/alpha-mm-v3.service`, and `tests/test_v3_features.py` (65/65 unit tests passing). See `CHANGELOG.md` for v0.2.0 and OOS comparison metrics (`-$32.27` / `-12.67 bps` in v2 → `-$1.83` / `-1.26 bps` in v3 on 12h unseen Dec 20 OOS replay, realized spread `+2.12 bps` clearing the `2.00 bps` maker fee).

## What's changed in v0.2.0

- Binance snapshot synchronisation retries with capped exponential backoff until recovery or shutdown instead of stopping after a fixed number of attempts.
- Paper execution supports deterministic random placement/cancel latency bounds (`min_latency_ms`, `max_latency_ms`, `random_seed`).
- Queue depth is no longer reduced automatically when displayed depth shrinks; cancellations are not assumed to be executions.
- Superseded in-flight quote commands are discarded rather than briefly activating stale prices.
- Parquet write failures restore the affected batches and are retried by the recorder loop; failure counters and last-error details are exposed on the recorder object.
- FRED refreshes are all-or-nothing: a partial API failure preserves the last known-good schedule instead of silently replacing it with an incomplete calendar.
- FRED release 17 is labelled H.10 Foreign Exchange Rates; release 18 remains H.15 Selected Interest Rates.
- Walk-forward fitting now uses a timestamp boundary and purges training labels that cross into the out-of-sample period. OOS replay warms up features on pre-boundary history without placing simulated orders.
- Unknown dataclass configuration keys now raise an error instead of being silently ignored.
- Background runner services are monitored; unexpected service exit initiates shutdown.
- Fixed the development dependency name (`httpx2` → `httpx`) and configured pytest's source path.

## Requirements

- Python 3.11 or newer (Python 3.11/3.12 recommended for broad scientific-package compatibility).
- Windows 10/11, macOS, or Linux.
- Internet access for Binance public streams and optional FRED requests.

## Windows + VS Code setup

1. Extract the ZIP to a normal folder, for example `C:\Projects\alpha-mm-v0.2`.
2. Open that folder in VS Code (`File → Open Folder`).
3. Open the integrated terminal (`Terminal → New Terminal`).
4. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation for this terminal, run:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

5. Upgrade pip and install the project with development and research dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -e ".[dev,research]"
   ```

6. Copy `.env.example` to `.env`. The FRED key is optional; without it, only the static macro events are available. Do not commit or share `.env`.
7. Select the `.venv` interpreter in VS Code (`Ctrl+Shift+P → Python: Select Interpreter`).

Linux/macOS activation is `source .venv/bin/activate`.

## First run: dashboard in mock mode

This is the safest way to verify that the app and dashboard start without connecting to Binance or FRED:

```powershell
python scripts/run_live_paper.py --mock
```

Open `http://127.0.0.1:8000` in your browser. Stop with `Ctrl+C`.

## Paper trading with live public market data

After mock mode works:

```powershell
# Run v5 configuration (recommended)
python scripts/run_live_paper.py --config config/v5.yaml

# Run simultaneous v4 control (fixed simulator, separate ledger, no duplicate Parquet)
python scripts/run_live_paper.py --config config/v4_control.yaml --port 8001 --no-recorder

# Or legacy v4 / v3 / v2 configs
python scripts/run_live_paper.py --config config/v4.yaml
python scripts/run_live_paper.py --config config/v3.yaml
python scripts/run_live_paper.py --config config/default.yaml
```

This connects to Binance public market-data streams and runs the local paper execution engine. It does **not** submit exchange orders. Keep the dashboard bound to localhost unless you deliberately understand the network exposure; do not expose it to the public internet.

Optional flags can be checked with:

```powershell
python scripts/run_live_paper.py --help
```

## Recording market data

The live paper runner records order-book snapshots and aggregate trades to `data/parquet/` by default. Configure output location, flush interval, and buffer size in `config/default.yaml` under `recorder`.

The recorder requires `pyarrow`, which is included in the base project dependencies. If recording fails, inspect the terminal logs and the recorder's `write_failures` / `last_error` diagnostics.

## Historical replay

After collecting Parquet data, replay a symbol:

```powershell
python scripts/replay_backtest.py --data-dir data/parquet --symbol SOLUSDT --mode replay
```

Walk-forward alpha calibration and parameter sweep:

```powershell
python scripts/replay_backtest.py --data-dir data/parquet --symbol SOLUSDT --mode walkforward --train-frac 0.70 --horizon-sec 5
```

The walk-forward procedure is chronological and purges training samples whose forward labels reach the OOS boundary. It still requires enough high-quality historical observations, and it is not a substitute for a final untouched holdout period or robust transaction-cost modelling.

## Monitoring and analytics

- Dashboard: `http://127.0.0.1:8000`
- Default market symbols: `SOLUSDT`, `SUIUSDT` (`config/v3.yaml` for v3, `config/default.yaml` for legacy v2).
- Parquet market data: `data/parquet/`
- SQLite paper ledger: `data/paper_ledger.sqlite3` (unless changed in config).
- Macro calendar: `config/macro_events.yaml`.
- Ledger comparison & audit tools: `scripts/audit_paper_ledger.py`, `scripts/compare_paper_ledgers.py`.
- Systemd template: `deploy/alpha-mm-v3.service` (bind to localhost or your Tailscale IP only).

To verify configured FRED release IDs, set `FRED_API_KEY` in `.env`, then run:

```powershell
python -m alpha_mm.signals.world_risk --verify-releases
```

Release schedules and publication times can change. Verify the names and actual release dates with FRED/the issuing agencies before relying on blackout windows. Static FOMC dates in the YAML are manually maintained and must be reviewed.

## Important configuration notes

- `latency_sim.min_latency_ms` / `max_latency_ms` control deterministic seeded uniform latency draws. The same seed and event sequence reproduce the same simulated latency sequence.
- `cancel_shrink_queue: false` is the conservative default. Setting it to `true` makes queue estimates more optimistic because displayed depth reductions can include cancellations.
- `strategy` settings in `config/default.yaml` are research defaults, not calibrated production parameters.
- API failure preserves the last known FRED schedule. If the process starts without a key, it uses the configured static events only; check logs and `WorldRiskMonitor.data_status` rather than assuming macro coverage is complete.

## Tests

Install development dependencies, then run:

```powershell
pytest -q
```

Compilation check:

```powershell
python -m compileall -q src scripts tests
```

## Known limitations before any real-money consideration

- No live order-placement adapter exists in this project.
- Queue position is still an approximation; the public feed does not reveal your true exchange queue priority.
- Print-through and trade/book event ordering remain simplified assumptions.
- Funding, liquidation, portfolio margin, exchange filters refresh, rate limits, reconnect quote cancellation, and market impact need dedicated validation.
- The macro sidecar's static-only mode is not a complete economic calendar.
- Backtest results can still be distorted by historical data quality, survivorship/selection effects, latency assumptions, and unmodelled costs.

Treat v0.5.0 (v5) as an active paper-trading research baseline, not a production trading system.
