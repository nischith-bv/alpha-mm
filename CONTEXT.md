# Project: alpha-mm (Alpha-Skewed Crypto Market Maker)

## 1. Mission & Core Philosophy

**Current packaged baseline:** v0.4.0 / v4 (paper-trading/research only; live on EC2 with `config/v4.yaml`, Parquet recorder enabled on `SOLUSDT`/`SUIUSDT` + record-only `NEARUSDT`/`APTUSDT`). See `README.md` and `CHANGELOG.md` for setup, changes, OOS results, and remaining limitations.
Build a modular Python `asyncio` **alpha-skewed market maker** combining the **Avellaneda-Stoikov** inventory-control framework with **Cartea-Jaimungal** short-horizon microstructure drift, paired with a **FRED API macro risk gate** (`world_risk.py`).

Design principles:
- **Honest simulation over optimistic backtests:** Limit fills require configurable wire latency plus FIFO queue-ahead depletion from actual market trades—not naive touch-fills.
- **Diagnostics over total P&L alone:** Decompose P&L into Spread P&L, Inventory P&L, and Fees, and measure post-fill markouts at +1s, +5s, and +30s.
- **Modular & swappable:** Strategy math stays decoupled from exchange adapters and HTTP APIs. Keep `AlphaModel` and `ExecutionEngine` behind abstract protocols so Ridge/LightGBM/ONNX models or live exchange connectors swap in without rewriting core logic.
- **Paper-first validation:** Follow live L2 recording -> offline walk-forward replay -> frozen live paper forward test before considering small-size live testing.
- **Keep secrets out of Git:** Store `FRED_API_KEY`, any future exchange keys, and private server IPs in `.env` (gitignored), not in source files or `CONTEXT.md`.

---

## 2. Locked-In Stack & Decisions
- **Repository:** `alpha-mm` (GitHub: `nischith-bv/alpha-mm`, branch `main`, `.gitignore` configured).
- **Language / Runtime:** Python 3.11+ with `asyncio`.
  - Core v1 packages: `websockets`, `aiohttp`, `numpy`, `pyarrow`, `pyyaml`, `python-dotenv`, `fastapi`, `uvicorn`, `pytest`, `httpx2`.
  - Offline calibration/training packages: `pandas`, `scikit-learn` (and optionally `lightgbm` / `onnxruntime` later).
- **Venue (v1 Data & Paper):** Binance USD-M Futures (public market data, no API key required for read-only streams).
  - Baseline regular-tier fee constants (verify against current exchange schedule before any live test): `maker_fee = 0.00020` (0.020%), `taker_fee = 0.00050` (0.050%); optional BNB discount tier: 0.018% / 0.045%.
- **Symbols (Dual-Pair Testbed):**
  - `SOLUSDT` — high trade velocity for fast queue debugging and dense markout data.
  - `SUIUSDT` — wider typical spreads for realistic retail maker-fee clearance testing.
- **IRL Macro Risk Layer:** **FRED API** (free key from `fredaccount.stlouisfed.org`, rate limit 120 req/min). Runs as an isolated slow async sidecar and writes an atomic in-memory `MacroRiskState`—never called inside the 100ms orderbook/quoting loop.
- **Compute Split:**
  - Development & Nights 1–3: local dev machine (or existing EC2 box).
  - Offline Parquet replay & alpha training: local laptop (NVIDIA RTX 4050, 16 GB RAM).
  - 24/7 dedicated multi-pair recording + live paper server (Night 4+): AWS EC2 `c7g.large` (2 vCPU, 4 GiB RAM, Graviton3 ARM64) or `c7i.large` (2 vCPU, 4 GiB RAM, Intel Xeon x86_64) in `ap-northeast-1` (Tokyo). Verify current regional pricing in AWS before launch.

---

## 3. External API Contracts

### Binance USD-M Futures (Split WebSocket Routing)
Keep `/public` and `/market` on **separate WebSocket connections** (legacy `/ws` and `/stream` base URLs were decommissioned in April 2026):
- **High-frequency book feed (`/public`):**
  `wss://fstream.binance.com/public/stream?streams=solusdt@depth@100ms/suiusdt@depth@100ms`
- **Trade tape feed (`/market`):**
  `wss://fstream.binance.com/market/stream?streams=solusdt@aggTrade/suiusdt@aggTrade`
- **REST Depth Snapshot (initial sync & resyncs):**
  `https://fapi.binance.com/fapi/v1/depth?symbol={SYMBOL}&limit=1000`
- **Diff depth payload (`depthUpdate`):**
  `e`, `E` (event time ms), `T` (transaction time ms), `s` (symbol), `U` (firstUpdateId), `u` (finalUpdateId), `pu` (previous event finalUpdateId), `b` (bids `[price, qty]`), `a` (asks `[price, qty]`), plus optional post-migration `ps` / `st` fields.
- **Local L2 Book Sync Procedure:**
  1. Connect to `/public` diff stream and buffer incoming `depthUpdate` events per symbol.
  2. Fetch REST depth snapshot (`lastUpdateId`).
  3. Discard buffered events where `u < lastUpdateId`.
  4. Apply the first buffered event where `U <= lastUpdateId <= u`.
  5. For every subsequent event, verify `pu == prev_u`. On gap/mismatch or disconnect, clear local state and re-run steps 1–4.
  6. Absolute quantity semantics: `qty == 0` deletes that price level (deleting a non-existent level is valid). Use `Decimal` or integer ticks for exact book keys; project top-N levels to `float64` arrays for fast signal math.

### FRED API (Macro Release Calendar & Vintage Series)
- **All upcoming/historical release dates:**
  `https://api.stlouisfed.org/fred/releases/dates?api_key={FRED_API_KEY}&file_type=json&include_release_dates_with_no_data=true`
  (`include_release_dates_with_no_data=true` is required to include future scheduled release dates.)
- **Specific release dates:**
  `https://api.stlouisfed.org/fred/release/dates?release_id={ID}&api_key={FRED_API_KEY}&file_type=json&include_release_dates_with_no_data=true`
- **Core release IDs (verify names via `fred/releases` on Night 3):**
  `10` (CPI), `46` (PPI), `50` (Employment Situation), `53` (GDP), `18` (H.15 Selected Interest Rates).
- **Timestamp caveat:** FRED returns release *dates*, not exact minute-level publish times. Map high-impact release IDs to known UTC publish times in `config/macro_events.yaml` (plus an optional static UTC FOMC list) and apply conservative blackout windows (e.g., 5–15 min pre/post release).
- **v2 macro backtesting note:** Use ALFRED vintage/real-time parameters (`realtime_start`/`realtime_end`) if backtesting macro series (`CPIAUCSL`, `UNRATE`, `FEDFUNDS`) to avoid revision lookahead bias.

---

## 4. Core Mathematics
Computed on each quote cycle (e.g., 500ms–1s, throttled unless target quotes shift by >= 1 tick):

1. **Reservation Price (`r_t`):**
   `r_t = (s_t + alpha_hat + alpha_macro) - q_t * gamma * (sigma_t ** 2) * tau`
   - `s_t`: mid-price `(best_bid + best_ask) / 2`
   - `alpha_hat`: bounded short-horizon microstructure drift (Micro-Price offset, multi-level OBI, OFI, trade-flow imbalance)
   - `alpha_macro`: slow macro prior from `MacroRiskState` (defaults to `0.0` in v1)
   - `q_t`: net inventory in base units (`> 0` long, `< 0` short)
   - `gamma`: inventory risk aversion; `sigma_t`: EWMA realized volatility; `tau`: fixed rolling risk horizon for 24/7 crypto

2. **Optimal Spread & Hard Fee Floor (`delta_total`):**
   `delta_as = gamma * (sigma_t ** 2) * tau + (2 / gamma) * ln(1 + gamma / kappa_t)`
   `delta_total = max(spread_mult * delta_as, 2 * maker_fee * s_t + min_edge)`
   - `bid_px = round_down_tick(r_t - delta_total / 2)`
   - `ask_px = round_up_tick(r_t + delta_total / 2)`
   - Post-only guard: never cross the opposite best quote (`bid_px < best_ask`, `ask_px > best_bid`).

3. **Post-Fill Markout:**
   - Buy fill: `markout(dt) = mid(t + dt) - fill_px`
   - Sell fill: `markout(dt) = fill_px - mid(t + dt)`
   - Horizons: `dt in {1s, 5s, 30s}`.

---

## 5. End-to-End Pipeline & Data Flow
1. `feeds/binance_ws.py` + `feeds/orderbook.py` -> maintains sequence-verified L2 books + streams `aggTrade`.
2. `recorder/parquet_sink.py` -> non-blocking buffered writer saving top-N L2 snapshots, trades, and active `risk_mode` into rotating daily Parquet files.
3. `signals/features.py` + `signals/alpha.py` -> computes Micro-Price, OBI (L1/L5/L10), OFI, trade-flow imbalance, EWMA `sigma`, fill intensity `kappa`, toxicity flag, and `alpha_hat`.
4. `signals/world_risk.py` (Night 3–4 slow sidecar) -> polls FRED API release dates and updates atomic `MacroRiskState` (`NORMAL` / `CAUTION` / `DEFENSIVE`, `spread_mult`, `size_mult`, `macro_prior_bps`, `reason`). Defaults to `NORMAL` (`1.0x`) until wired in.
5. `strategy/quoter.py` -> computes `r_t`, spread floor, tick rounding, post-only checks, inventory caps, drawdown kill-switch, and requote throttling.
6. `execution/paper_sim.py` -> injects wire cancel/replace latency (e.g., 80–150 ms), tracks FIFO `queue_ahead` at placed quote price, fills strictly when real `aggTrade` flow consumes queue or prints through quote, applies maker fees, updates cash & `q_t`.
7. `analytics/markouts.py` -> tracks +1s/+5s/+30s markouts, splits Spread P&L vs. Inventory P&L vs. Fees, persists fills/snapshots to SQLite.
8. `web/dashboard.py` -> FastAPI + WebSocket live UI (L2 ladder + active quotes + `r_t`, inventory, P&L split, markout curve, FRED catalyst countdown + `MacroRiskState` banner).

---

## 6. Target Repository Layout

    alpha-mm/
    ├── CONTEXT.md
    ├── .env.example               # FRED_API_KEY= (actual .env is gitignored)
    ├── .gitignore
    ├── pyproject.toml
    ├── config/
    │   ├── default.yaml           # Symbols, fees, latency sim, A-S & risk knobs
    │   └── macro_events.yaml      # Release ID -> UTC publish time & blackout window
    ├── src/alpha_mm/
    │   ├── __init__.py
    │   ├── core/
    │   │   ├── events.py          # Shared frozen dataclasses
    │   │   └── interfaces.py      # Abstract AlphaModel & ExecutionEngine protocols
    │   ├── feeds/
    │   │   ├── binance_ws.py      # Split /public + /market WS manager w/ backoff
    │   │   └── orderbook.py       # Sequence-verified local L2 orderbook
    │   ├── recorder/
    │   │   └── parquet_sink.py    # Async rotating L2 + trade Parquet writer
    │   ├── signals/
    │   │   ├── features.py        # Micro-price, OBI, OFI, trade flow, sigma, kappa, toxicity
    │   │   ├── alpha.py           # Linear microstructure alpha (swappable w/ ML/ONNX)
    │   │   └── world_risk.py      # FRED API sidecar -> MacroRiskState
    │   ├── strategy/
    │   │   └── quoter.py          # A-S + CJ skew, fee floor, post-only, risk caps
    │   ├── execution/
    │   │   └── paper_sim.py       # Latency + FIFO queue-aware paper matching engine
    │   ├── analytics/
    │   │   └── markouts.py        # Spread/Inv P&L split, +1s/+5s/+30s markouts, SQLite
    │   └── web/
    │       └── dashboard.py       # FastAPI + WebSocket live telemetry UI
    ├── scripts/
    │   ├── run_monitor.py         # Night 1 CLI verifying live L2 sync + recording
    │   ├── run_live_paper.py      # Full live paper-trading daemon
    │   └── replay_backtest.py     # Offline Parquet replay & walk-forward tuning
    └── tests/

---

## 7. Shared Data Contracts (`core/events.py` — Keep Consistent Across Chats)
- `BookSnapshot`: `symbol`, `ts_exchange_ms`, `ts_local_ns`, `last_update_id`, `bids: list[tuple[float, float]]`, `asks: list[tuple[float, float]]`, `mid`, `spread`, `micro_price`, `obi_l1`, `obi_l5`
- `TradeEvent`: `symbol`, `ts_exchange_ms`, `ts_local_ns`, `agg_trade_id`, `price`, `qty`, `is_buyer_maker` (`True` = aggressive SELL hit a resting bid; `False` = aggressive BUY lifted a resting ask)
- `MacroRiskState`: `risk_mode` (`"NORMAL" | "CAUTION" | "DEFENSIVE"`), `spread_mult`, `size_mult`, `macro_prior_bps`, `next_event_name`, `next_event_utc`, `reason`, `updated_ts`
- `SignalState`: `symbol`, `ts_local_ns`, `mid`, `alpha_hat`, `sigma`, `kappa`, `toxic`, `obi_l5`, `ofi`, `trade_imbalance`
- `TargetQuotes`: `symbol`, `ts_local_ns`, `bid_px: float | None`, `ask_px: float | None`, `bid_qty`, `ask_qty`, `reservation_px`, `reason`
- `FillEvent`: `symbol`, `order_id`, `side` (`"BUY" | "SELL"`), `price`, `qty`, `fee`, `mid_at_fill`, `queue_ahead_start`, `risk_mode`, `ts_fill_ns`

---

## 8. 4-Night Build Roadmap & Current Status
- **[x] Night 1 (Done):** Core contracts, sequence-verified L2 book, split `/public` + `/market` Binance WS feeds, rotating Parquet recorder, and `run_monitor.py` verified.
  - **Verified:** 5/5 `pytest` unit tests passing, forced-gap auto-resync verified, 10-minute live run completed with 0 gaps (`SOLUSDT` ~1.85 bps 1-tick spread / ~5.7 tps; `SUIUSDT` ~1.93 bps 1-tick spread / ~2.1 tps; 11,074 book rows + 4,680 trade rows flushed cleanly).
- **[x] Night 2 (Done):** `execution/paper_sim.py` (latency-injected cancel/replace queue, FIFO queue-ahead depletion respecting `is_buyer_maker`, print-through sweeps, post-only guard, and `AsyncPaperExecutionEngine` adapter), `core/interfaces.py` (`ExecutionEngine` updated with `on_book`, `cancel_all`, `get_position`), and `analytics/markouts.py` (exact Spread/Inventory/Fees P&L decomposition, +1s/+5s/+30s markouts, WAL-mode SQLite ledger).
  - **Verified:** 12/12 `pytest` unit tests passing (`test_orderbook.py`, `test_paper_sim.py`, `test_markouts.py`); local `.env` `FRED_API_KEY` verified live against `release_id=10` (Consumer Price Index).
- **[x] Night 3 (Done):** `signals/features.py`, `signals/alpha.py`, `strategy/quoter.py`, `signals/world_risk.py` (FRED API sidecar + `config/macro_events.yaml`), and `scripts/replay_backtest.py`.
- **[x] Night 4 (Local Stack Done; EC2 Deploy Next):** `web/dashboard.py` (`TelemetryStore` + FastAPI/WebSocket live UI), `scripts/run_live_paper.py` (`LivePaperRunner` with `--mock` and full live pipeline wiring), and `tests/test_dashboard.py`.
  - **Verified:** Dashboard & WS stream verified in `--mock` and live modes against Binance USD-M Futures (`SOLUSDT`/`SUIUSDT`) + live FRED schedule resolution; A-S + microstructure skew, FIFO queue fills, P&L split, and +1s/+5s/+30s markouts all reconciling live.
  - **Remaining:** Push cleaned repo to `main` and deploy `systemd` service on AWS `ap-northeast-1` (`c7g.large` / `c7i.large`) for a 7-day continuous recording + live paper run.

---

## 9. 7-Day Live Paper Run & Offline Calibration Loop
1. Run `run_live_paper.py` continuously for ~7 days on EC2 (`ap-northeast-1`), recording `SOLUSDT` + `SUIUSDT` top-20 L2 depth, `aggTrade`, and active `risk_mode` into daily Parquet files alongside the SQLite fill/markout ledger.
2. Pull Parquet + SQLite data locally via `rsync` and run an offline walk-forward split (e.g., fit Days 1–4, evaluate Days 5–7 out-of-sample): fit regularized Ridge weights for `alpha_hat`, sweep `gamma`, `min_edge_bps`, and toxicity thresholds.
3. Freeze calibrated weights and run a second 3–7 day forward paper validation window (updating only rolling `sigma`, `kappa`, and feature normalization online) before considering small-size live testing.

---

## 10. Rules for the AI Assistant in This Chat
1. Strictly follow the file tree and dataclass names in Section 7—do not rename fields or redesign unrelated modules without asking first.
2. Stay scoped to the current night's deliverables. Do not jump ahead and output Night 2–4 modules prematurely.
3. Deliver complete, runnable code with type hints, clean error handling, and concise unit tests or verification commands.
4. Double-check `is_buyer_maker` trade direction and Binance `pu == prev_u` edge cases whenever touching order flow, queue fills, or L2 book code.

---

## 11. Scratchpad / Ideas (Add Notes Between Nights)
- *(Optional future upgrade)* Feed slow regime bias or RSS headline velocity from `market-pulse-agent` into `world_risk.py`.
- *(Optional future upgrade)* Test additional mid-cap perps (`AVAXUSDT`, `LINKUSDT`) or swap in a Hyperliquid execution adapter once paper markouts validate.
