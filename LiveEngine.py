# LiveEngine.py  — DAILY VERSION
import os, time, math, csv
from datetime import datetime, timedelta, timezone, time as dtime
from zoneinfo import ZoneInfo
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, ClosePositionRequest, GetOrdersRequest

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from signals import PairsEngine, ENTER_LONG, ENTER_SHORT, EXIT

# ------------ CONFIG (edit tickers/params if needed) ------------
TICK_X = "CL"       # independent leg (X)
TICK_Y = "KMB"      # dependent leg (Y)

# Polling (daily): check every 10 minutes; act once per new daily bar after 16:05 ET
POLL_SECS = 600

# Strategy params (keep what you want; these are examples)
ENGINE_PARAMS = dict(beta_lookback=95, z_lookback=28, z_entry=1.75, z_exit=0.5, stake_pct=0.75)
INVERT_SIGNALS = False  # flip entries if you want to test momentum instead of mean reversion

# --- lightweight trade log ---
TRADE_LOG = Path("trades_log.csv")
if not TRADE_LOG.exists():
    TRADE_LOG.write_text(
        "ts_entry,ts_exit,side,size_x,size_y,entry_z,exit_z,entry_beta,exit_beta,"
        "px_x_in,px_y_in,px_x_out,px_y_out,est_pnl\n"
    )
current = None

# Cap gross exposure as % of equity (1.00 = 100%)
GROSS_CAP_PCT = 1.00

# Market/EOD settings (Eastern Time)
EOD_TZ = ZoneInfo("America/New_York")
DAILY_ACT_TIME = dtime(16, 5)   # wait until after official close to use final daily bar
EOD_FLATTEN_TIME = dtime(15, 55)  # safety flatten (still kept)

# ------------ AUTH ------------
load_dotenv()
KEY = os.getenv("APCA_API_KEY_ID")
SEC = os.getenv("APCA_API_SECRET_KEY")
BASE = os.getenv("APCA_API_BASE_URL", "https://paper-api.alpaca.markets/v2")
if not KEY or not SEC:
    raise RuntimeError("Missing Alpaca keys in .env (APCA_API_KEY_ID / APCA_API_SECRET_KEY).")

tclient = TradingClient(KEY, SEC, paper=("paper" in BASE))
dclient = StockHistoricalDataClient(KEY, SEC)
engine = PairsEngine(**ENGINE_PARAMS)

# ------------ HELPERS ------------
def equity_float() -> float:
    acct = tclient.get_account()
    # use equity if available, else cash
    return float(acct.equity or acct.cash or 0.0)

def positions_map():
    return {p.symbol: p for p in tclient.get_all_positions()}

def cancel_open(symbols):
    orders = tclient.get_orders(GetOrdersRequest(status="open"))
    for o in orders:
        if o.symbol in symbols:
            try:
                tclient.cancel_order_by_id(o.id)
            except Exception:
                pass

def market_qty(symbol: str, side: OrderSide, qty: int):
    if qty <= 0:
        return
    req = MarketOrderRequest(
        symbol=symbol,
        qty=qty,  # integer shares; switch to notional if you want fractional
        side=side,
        time_in_force=TimeInForce.DAY
    )
    tclient.submit_order(req)

def close_symbol(sym: str, timeout_sec: int = 10) -> bool:
    cancel_open([sym])
    pmap = positions_map()
    if sym not in pmap or float(pmap[sym].qty) == 0:
        print(f"{sym} already flat.")
        return True
    try:
        resp = tclient.close_position(sym)  # close 100%
        print(f"Close requested for {sym}: {resp}")
    except Exception as e:
        print("percentage close failed, trying qty…", e)
        qty_str = str(pmap[sym].qty).lstrip("-") or "0"
        if qty_str == "0":
            print(f"{sym} already flat.")
            return True
        try:
            resp = tclient.close_position(sym, qty=qty_str)
            print(f"Close requested for {sym} (qty={qty_str}): {resp}")
        except Exception as e2:
            print(f"ERROR: close by qty also failed for {sym}: {e2}")
            return False

    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        pmap = positions_map()
        if sym not in pmap or float(pmap[sym].qty) == 0:
            print(f"{sym} flattened.")
            return True
        time.sleep(0.5)

    print(f"WARNING: {sym} not flat after close request.")
    return False

def cap_sizes_to_gross(size_x: int, size_y: int, x_price: float, y_price: float, equity: float) -> tuple[int, int, float]:
    gross = abs(size_x * x_price) + abs(size_y * y_price)
    cap = equity * GROSS_CAP_PCT
    if gross <= cap or gross == 0:
        return size_x, size_y, 1.0
    scale = cap / gross
    sx = int(max(0, math.floor(size_x * scale)))
    sy = int(max(0, math.floor(size_y * scale)))
    return sx, sy, scale

def now_et() -> datetime:
    return datetime.now(EOD_TZ)

# ------------ DAILY DATA ------------
def fetch_daily_closes(sym_x: str, sym_y: str, lookback_days: int = 250):
    """
    Pull recent DAILY bars for both legs. Uses SIP daily bars (default feed).
    Returns a wide DF with columns [sym_x, sym_y] of close prices.
    """
    req = StockBarsRequest(
        symbol_or_symbols=[sym_x, sym_y],
        timeframe=TimeFrame.Day,
        start=(datetime.now(timezone.utc) - timedelta(days=lookback_days+10)),  # extra buffer
        limit=10000,
    )
    df = dclient.get_stock_bars(req).df
    if df.empty:
        return pd.DataFrame()
    close_wide = df["close"].unstack(level=0).dropna(subset=[sym_x, sym_y], how="any")
    return close_wide

def get_pair_last_daily_close(sym_x: str, sym_y: str):
    """
    Return (x_close, y_close, ts) for the most recent DAILY bar present for both legs.
    """
    wide = fetch_daily_closes(sym_x, sym_y, lookback_days=30)
    if wide.empty:
        return None, None, None
    ts = wide.index[-1]
    return float(wide.at[ts, sym_x]), float(wide.at[ts, sym_y]), ts

def warmup_engine_daily(engine, sym_x: str, sym_y: str, lookback_days: int = 250):
    """
    Feed recent DAILY closes so beta/z history is ready.
    """
    close_wide = fetch_daily_closes(sym_x, sym_y, lookback_days=lookback_days)
    if close_wide.empty:
        print("Warmup: no daily bars retrieved.")
        return
    eq = equity_float()
    fed = 0
    for _, row in close_wide.iterrows():
        x_close = float(row[sym_x]); y_close = float(row[sym_y])
        engine.update(x_close, y_close, eq)
        fed += 1
    print(f"Warmup: fed {fed} DAILY bars into engine.")

# ------------ MAIN LOOP (DAILY) ------------
def loop_daily():
    """
    Checks once every POLL_SECS. Acts ONCE per *new* daily bar
    (after 16:05 ET) using the latest close for both legs.
    """
    global current
    last_signal_date = None  # remember last processed daily bar date

    acct = tclient.get_account()
    print(f"Account: {acct.status} | Cash: {acct.cash} | Equity: {acct.equity}")
    print(f"Running pairs (DAILY): +{TICK_Y}/-{TICK_X}. Ctrl+C to stop.")

    while True:
        try:
            ts_dt = now_et()
            ts = ts_dt.strftime("%Y-%m-%d %H:%M:%S")

            # Safety EOD flatten (kept, though daily trading won’t usually be in-position intraday)
            if ts_dt.time() >= EOD_FLATTEN_TIME and ts_dt.time() < DAILY_ACT_TIME:
                pos = positions_map()
                in_pair = (TICK_X in pos) or (TICK_Y in pos)
                if in_pair:
                    print(f"[{ts}] EOD auto-flatten (ET). Closing open positions…")
                    cancel_open([TICK_X, TICK_Y])
                    okx = close_symbol(TICK_X)
                    oky = close_symbol(TICK_Y)
                    if not (okx and oky):
                        pmap = positions_map()
                        if TICK_X in pmap:
                            side = OrderSide.SELL if float(pmap[TICK_X].qty) > 0 else OrderSide.BUY
                            market_qty(TICK_X, side, abs(int(float(pmap[TICK_X].qty))))
                        if TICK_Y in pmap:
                            side = OrderSide.SELL if float(pmap[TICK_Y].qty) > 0 else OrderSide.BUY
                            market_qty(TICK_Y, side, abs(int(float(pmap[TICK_Y].qty))))
                # continue through; we’ll act after DAILY_ACT_TIME

            # Only act after daily bar is finalized
            if ts_dt.time() < DAILY_ACT_TIME:
                time.sleep(POLL_SECS)
                continue

            # Fetch latest daily close for both legs
            x_close, y_close, bar_ts = get_pair_last_daily_close(TICK_X, TICK_Y)
            if x_close is None:
                print(f"[{ts}] Waiting for daily bars…")
                time.sleep(POLL_SECS)
                continue

            # Ensure we only process each daily bar once
            bar_date_local = bar_ts.astimezone(EOD_TZ).date() if bar_ts.tzinfo else bar_ts.date()
            if last_signal_date == bar_date_local:
                time.sleep(POLL_SECS)
                continue

            eq = equity_float()
            action, (size_x, size_y), d = engine.update(x_close, y_close, eq)
            print(f"[{bar_ts.astimezone(EOD_TZ):%Y-%m-%d}] z={d['z']:.2f} beta={d['beta']:.2f}")

            # flip signals if requested
            if INVERT_SIGNALS:
                if action == ENTER_SHORT:
                    action = ENTER_LONG
                elif action == ENTER_LONG:
                    action = ENTER_SHORT

            # Fail-safe exit if |z| <= z_exit while in a position
            pos = positions_map()
            in_pair = (TICK_X in pos) or (TICK_Y in pos)
            z_exit_thr = getattr(engine, "z_exit", ENGINE_PARAMS.get("z_exit", 0.7))
            if in_pair and abs(d["z"]) <= z_exit_thr:
                action = EXIT

            # Cap sizes by gross exposure BEFORE placing orders
            cap_sx, cap_sy, scale = cap_sizes_to_gross(size_x, size_y, x_close, y_close, eq)

            # If capped to zero, skip entry
            if (action in (ENTER_SHORT, ENTER_LONG)) and (cap_sx == 0 or cap_sy == 0):
                print(f"[{ts}] Entry skipped due to gross cap (>{GROSS_CAP_PCT:.0%} equity).")
                last_signal_date = bar_date_local
                time.sleep(POLL_SECS)
                continue

            # ---- ORDER PLACEMENT + LOG SNAPSHOT (daily bar) ----
            if action == ENTER_SHORT and not in_pair:
                # -Y / +X
                cancel_open([TICK_X, TICK_Y])
                market_qty(TICK_Y, OrderSide.SELL, qty=cap_sy)
                market_qty(TICK_X, OrderSide.BUY,  qty=cap_sx)
                current = dict(
                    ts_entry=ts, side="SHORT",
                    size_x=cap_sx, size_y=cap_sy,
                    entry_z=float(d['z']), entry_beta=float(d['beta']),
                    px_x_in=float(x_close), px_y_in=float(y_close)
                )

            elif action == ENTER_LONG and not in_pair:
                # +Y / -X
                cancel_open([TICK_X, TICK_Y])
                market_qty(TICK_Y, OrderSide.BUY,  qty=cap_sy)
                market_qty(TICK_X, OrderSide.SELL, qty=cap_sx)
                current = dict(
                    ts_entry=ts, side="LONG",
                    size_x=cap_sx, size_y=cap_sy,
                    entry_z=float(d['z']), entry_beta=float(d['beta']),
                    px_x_in=float(x_close), px_y_in=float(y_close)
                )

            elif action == EXIT and in_pair:
                cancel_open([TICK_X, TICK_Y])
                okx = close_symbol(TICK_X)
                oky = close_symbol(TICK_Y)
                if not (okx and oky):
                    pmap = positions_map()
                    if TICK_X in pmap:
                        side = OrderSide.SELL if float(pmap[TICK_X].qty) > 0 else OrderSide.BUY
                        market_qty(TICK_X, side, abs(int(float(pmap[TICK_X].qty))))
                    if TICK_Y in pmap:
                        side = OrderSide.SELL if float(pmap[TICK_Y].qty) > 0 else OrderSide.BUY
                        market_qty(TICK_Y, side, abs(int(float(pmap[TICK_Y].qty))))

                if current is not None:
                    try:
                        px_x_out = float(x_close); px_y_out = float(y_close)
                        if current.get("side") == "SHORT":   # -Y / +X
                            est_pnl = (current["px_y_in"] - px_y_out) * current["size_y"] + (px_x_out - current["px_x_in"]) * current["size_x"]
                        else:                                  # LONG = +Y / -X
                            est_pnl = (px_y_out - current["px_y_in"]) * current["size_y"] + (current["px_x_in"] - px_x_out) * current["size_x"]
                        with TRADE_LOG.open("a", newline="") as f:
                            csv.writer(f).writerow([
                                current["ts_entry"], ts, current["side"], current["size_x"], current["size_y"],
                                f"{current['entry_z']:.4f}", f"{float(d['z']):.4f}",
                                f"{current['entry_beta']:.4f}", f"{float(d['beta']):.4f}",
                                f"{current['px_x_in']:.4f}", f"{current['px_y_in']:.4f}",
                                f"{px_x_out:.4f}", f"{px_y_out:.4f}", f"{est_pnl:.2f}"
                            ])
                    finally:
                        current = None

            # mark we processed today’s bar
            last_signal_date = bar_date_local

        except KeyboardInterrupt:
            print("Exiting…")
            break
        except Exception as e:
            print("Error:", e)

        time.sleep(POLL_SECS)

# ------------ ENTRY POINT ------------
if __name__ == "__main__":
    # Prime the engine with DAILY bars so beta/z are ready
    warmup_engine_daily(engine, TICK_X, TICK_Y, lookback_days=250)

    x0, y0, ts0 = get_pair_last_daily_close(TICK_X, TICK_Y)
    if ts0:
        print(f"Last DAILY close @ {ts0.astimezone(EOD_TZ).strftime('%Y-%m-%d')} {TICK_X}={x0:.2f} {TICK_Y}={y0:.2f}")
    else:
        print(f"Last DAILY close: {TICK_X}={x0} {TICK_Y}={y0}")

    loop_daily()
