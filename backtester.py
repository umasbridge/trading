#!/usr/bin/env python3
"""
Stock Backtester — RSI, Bollinger Bands, MACD with IF_AND/IF_ELSE logic.

Usage:
  python3 backtester.py <config.json> [--filter winners|losers]
"""

import json
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf
import pandas_ta as ta

warnings.filterwarnings("ignore")


# ── Helpers ───────────────────────────────────────────────────────

def _v(row, col):
    val = row.get(col)
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def format_held(entry_dt, exit_dt):
    total_sec = int((exit_dt - entry_dt).total_seconds())
    if total_sec < 0:
        return "0m"
    d, rem = divmod(total_sec, 86400)
    h, rem = divmod(rem, 3600)
    m = rem // 60
    if d > 0:
        return f"{d}d {h}h" if h else f"{d}d"
    if h > 0:
        return f"{h}h {m}m" if m else f"{h}h"
    return f"{m}m"


def format_dt(dt, interval):
    if interval in ("1d", "1wk", "1mo"):
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%d %H:%M")


# ── Indicator computation ─────────────────────────────────────────

def ensure_indicators(df, condition):
    op = condition["op"]

    if op in ("IF_AND", "IF_ELSE"):
        for sub in condition["conditions"]:
            ensure_indicators(df, sub)
        return
    if op in ("always", "never"):
        return

    if op.startswith("rsi"):
        period = condition.get("period", 14)
        col = f"rsi_{period}"
        if col not in df.columns:
            df[col] = ta.rsi(df["Close"], length=period)

    elif op.startswith("sma_cross"):
        for period in (condition["fast"], condition["slow"]):
            col = f"sma_{period}"
            if col not in df.columns:
                df[col] = ta.sma(df["Close"], length=period)

    elif op == "breakout_above":
        period = condition.get("period", 60)
        col = f"high_{period}"
        if col not in df.columns:
            df[col] = df["High"].rolling(window=period).max().shift(1)

    elif op == "breakout_below":
        period = condition.get("period", 60)
        col = f"low_{period}"
        if col not in df.columns:
            df[col] = df["Low"].rolling(window=period).min().shift(1)

    elif op.startswith("bb_"):
        period = condition.get("period", 20)
        std = float(condition.get("std", 2.0))
        pfx = f"bb_{period}_{std}"
        if f"{pfx}_lower" not in df.columns:
            bb = ta.bbands(df["Close"], length=period, std=std)
            if bb is not None:
                c = bb.columns.tolist()
                df[f"{pfx}_lower"] = bb[c[0]]
                df[f"{pfx}_mid"] = bb[c[1]]
                df[f"{pfx}_upper"] = bb[c[2]]
                df[f"{pfx}_bw"] = bb[c[3]]
                df[f"{pfx}_pctb"] = bb[c[4]]

    elif op.startswith("macd_"):
        fast = condition.get("fast", 12)
        slow = condition.get("slow", 26)
        sig = condition.get("signal", 9)
        pfx = f"macd_{fast}_{slow}_{sig}"
        if f"{pfx}_line" not in df.columns:
            m = ta.macd(df["Close"], fast=fast, slow=slow, signal=sig)
            if m is not None:
                c = m.columns.tolist()
                df[f"{pfx}_line"] = m[c[0]]
                df[f"{pfx}_hist"] = m[c[1]]
                df[f"{pfx}_signal"] = m[c[2]]


# ── Condition evaluation ──────────────────────────────────────────

def evaluate(row, prev, cond):
    op = cond["op"]

    if op == "IF_AND":
        return all(evaluate(row, prev, c) for c in cond["conditions"])
    if op == "IF_ELSE":
        return any(evaluate(row, prev, c) for c in cond["conditions"])
    if op == "always":
        return True
    if op == "never":
        return False

    # RSI
    if op == "rsi_below":
        v = _v(row, f"rsi_{cond.get('period', 14)}")
        return v is not None and v < cond["threshold"]
    if op == "rsi_above":
        v = _v(row, f"rsi_{cond.get('period', 14)}")
        return v is not None and v > cond["threshold"]

    # SMA crossover
    if op in ("sma_cross_above", "sma_cross_below"):
        if not prev:
            return False
        f, s = cond["fast"], cond["slow"]
        cf, cs = _v(row, f"sma_{f}"), _v(row, f"sma_{s}")
        pf, ps = _v(prev, f"sma_{f}"), _v(prev, f"sma_{s}")
        if any(x is None for x in [cf, cs, pf, ps]):
            return False
        if op == "sma_cross_above":
            return pf <= ps and cf > cs
        return pf >= ps and cf < cs

    # Breakout
    if op == "breakout_above":
        h = _v(row, f"high_{cond.get('period', 60)}")
        return h is not None and row["Close"] > h
    if op == "breakout_below":
        lo = _v(row, f"low_{cond.get('period', 60)}")
        return lo is not None and row["Close"] < lo

    # Bollinger Bands
    if op.startswith("bb_"):
        p = cond.get("period", 20)
        std = float(cond.get("std", 2.0))
        pfx = f"bb_{p}_{std}"
        if op == "bb_below_lower":
            v = _v(row, f"{pfx}_lower")
            return v is not None and row["Close"] < v
        if op == "bb_above_upper":
            v = _v(row, f"{pfx}_upper")
            return v is not None and row["Close"] > v
        if op == "bb_above_lower":
            v = _v(row, f"{pfx}_lower")
            return v is not None and row["Close"] > v
        if op == "bb_below_upper":
            v = _v(row, f"{pfx}_upper")
            return v is not None and row["Close"] < v
        if op == "bb_percent_below":
            v = _v(row, f"{pfx}_pctb")
            return v is not None and v < cond["threshold"]
        if op == "bb_percent_above":
            v = _v(row, f"{pfx}_pctb")
            return v is not None and v > cond["threshold"]

    # MACD
    if op.startswith("macd_"):
        fast = cond.get("fast", 12)
        slow = cond.get("slow", 26)
        sig = cond.get("signal", 9)
        pfx = f"macd_{fast}_{slow}_{sig}"
        if op in ("macd_cross_above", "macd_cross_below"):
            if not prev:
                return False
            cm, cs = _v(row, f"{pfx}_line"), _v(row, f"{pfx}_signal")
            pm, ps = _v(prev, f"{pfx}_line"), _v(prev, f"{pfx}_signal")
            if any(x is None for x in [cm, cs, pm, ps]):
                return False
            if op == "macd_cross_above":
                return pm <= ps and cm > cs
            return pm >= ps and cm < cs
        if op == "macd_above_zero":
            v = _v(row, f"{pfx}_line")
            return v is not None and v > 0
        if op == "macd_below_zero":
            v = _v(row, f"{pfx}_line")
            return v is not None and v < 0
        if op == "macd_histogram_positive":
            v = _v(row, f"{pfx}_hist")
            return v is not None and v > 0
        if op == "macd_histogram_negative":
            v = _v(row, f"{pfx}_hist")
            return v is not None and v < 0

    raise ValueError(f"Unknown op: {op}")


# ── Data fetching ─────────────────────────────────────────────────

WARMUP_DAYS = {"5m": 10, "15m": 21, "30m": 45, "1h": 90, "1d": 400}


def fetch(symbol, start, end, interval):
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)
    warmup = WARMUP_DAYS.get(interval, 120)
    warmup_dt = start_dt - timedelta(days=warmup)

    df = yf.Ticker(symbol).history(
        start=warmup_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval=interval,
    )
    if df.empty:
        return df, start_dt

    df = df.reset_index()
    dt_col = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(columns={dt_col: "dt"})
    df["dt"] = pd.to_datetime(df["dt"])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_localize(None)

    return df, start_dt


# ── Backtest engine ───────────────────────────────────────────────

def backtest(config):
    symbols = config["symbols"]
    capital = config.get("initialCapital", 1000000)
    interval = config.get("interval", "1d")
    start = config["startDate"]
    end = config["endDate"]
    enter = config["enter"]
    exit_cond = config["exit"]
    sl = config.get("stopLoss")
    tp = config.get("takeProfit")

    sizing = config.get("positionSize", {})
    mode = sizing.get("mode", "equal")
    fixed_amount = sizing.get("amount", 100000)

    all_trades = []
    total = len(symbols)

    for idx, sym in enumerate(symbols, 1):
        print(f"  [{idx}/{total}] {sym} ", end="", flush=True)

        df, start_dt = fetch(sym, start, end, interval)
        if df.empty:
            print("— no data")
            continue

        ensure_indicators(df, enter)
        ensure_indicators(df, exit_cond)

        trade_df = df[df["dt"] >= pd.Timestamp(start_dt)].reset_index(drop=True)
        if trade_df.empty:
            print("— no data in range")
            continue

        if mode == "equal":
            pos_capital = capital / len(symbols)
        elif mode == "all-in":
            pos_capital = capital
        elif mode == "fixed":
            pos_capital = fixed_amount
        else:
            pos_capital = capital / len(symbols)

        position = None
        sym_trades = 0

        for i in range(len(trade_df)):
            row = trade_df.iloc[i].to_dict()
            prev = trade_df.iloc[i - 1].to_dict() if i > 0 else None
            price = row["Close"]
            dt = row["dt"]

            if position is None:
                if evaluate(row, prev, enter):
                    shares = int(pos_capital / price)
                    if shares > 0:
                        position = {
                            "entry_dt": dt,
                            "entry_price": price,
                            "shares": shares,
                        }
            else:
                pnl_pct = (price - position["entry_price"]) / position["entry_price"]
                reason = ""

                if sl and pnl_pct <= -sl:
                    reason = "stop loss"
                elif tp and pnl_pct >= tp:
                    reason = "take profit"
                elif evaluate(row, prev, exit_cond):
                    reason = "signal"
                elif i == len(trade_df) - 1:
                    reason = "end of data"

                if reason:
                    pnl = position["shares"] * (price - position["entry_price"])
                    all_trades.append({
                        "symbol": sym,
                        "entry_dt": position["entry_dt"],
                        "entry_price": position["entry_price"],
                        "exit_dt": dt,
                        "exit_price": price,
                        "shares": position["shares"],
                        "pnl": pnl,
                        "pnl_pct": pnl_pct,
                        "reason": reason,
                    })
                    sym_trades += 1
                    position = None

        print(f"— {sym_trades} trade{'s' if sym_trades != 1 else ''}")

    return all_trades, capital


# ── Output ────────────────────────────────────────────────────────

def print_table(trades, interval, filt=None):
    if filt == "winners":
        trades = [t for t in trades if t["pnl"] > 0]
    elif filt == "losers":
        trades = [t for t in trades if t["pnl"] < 0]

    if not trades:
        print("\n  No trades to display.\n")
        return trades

    rows = []
    for t in trades:
        reason_str = t["reason"] if t["reason"] == "end of data" else ""
        rows.append([
            t["symbol"],
            format_dt(t["entry_dt"], interval),
            format_dt(t["exit_dt"], interval),
            format_held(t["entry_dt"], t["exit_dt"]),
            f"{'+'if t['pnl'] >= 0 else ''}₹{t['pnl']:,.2f}",
            reason_str,
        ])

    headers = ["Symbol", "Entry", "Exit", "Held", "P&L", "Reason"]
    widths = [max(len(headers[j]), max(len(r[j]) for r in rows)) for j in range(len(headers))]

    hdr = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    sep = "  ".join("─" * w for w in widths)

    print(f"\n  {hdr}")
    print(f"  {sep}")
    for r in rows:
        print(f"  {'  '.join(r[j].ljust(widths[j]) for j in range(len(r)))}")
    print()
    return trades


def print_summary(trades, capital, config):
    total_pnl = sum(t["pnl"] for t in trades)
    winners = [t for t in trades if t["pnl"] > 0]
    losers = [t for t in trades if t["pnl"] <= 0]

    print(f"{'═' * 56}")
    print(f"  {config.get('name', 'Backtest')}  |  {config.get('interval', '1d')}  |  {config['startDate']} → {config['endDate']}")
    print(f"{'═' * 56}")
    print(f"  Capital:     ₹{capital:>14,.2f}")
    print(f"  Final:       ₹{capital + total_pnl:>14,.2f}")
    print(f"  P&L:         ₹{total_pnl:>+14,.2f}  ({total_pnl / capital * 100:+.2f}%)")
    print(f"  Trades:       {len(trades):>14}")
    print(f"  Winners:      {len(winners):>14}")
    print(f"  Losers:       {len(losers):>14}")
    if trades:
        print(f"  Win rate:     {len(winners) / len(trades) * 100:>13.1f}%")
    if winners:
        print(f"  Best trade:  ₹{max(t['pnl'] for t in winners):>+14,.2f}")
    if losers:
        print(f"  Worst trade: ₹{min(t['pnl'] for t in losers):>+14,.2f}")
    print(f"{'═' * 56}\n")


def save_results(trades, capital, config, out_path):
    total_pnl = sum(t["pnl"] for t in trades)
    winners = [t for t in trades if t["pnl"] > 0]

    result = {
        "strategy": config.get("name", "Backtest"),
        "interval": config.get("interval", "1d"),
        "period": {"start": config["startDate"], "end": config["endDate"]},
        "initialCapital": capital,
        "finalCapital": round(capital + total_pnl, 2),
        "totalPnl": round(total_pnl, 2),
        "returnPct": round(total_pnl / capital * 100, 2),
        "totalTrades": len(trades),
        "winners": len(winners),
        "losers": len(trades) - len(winners),
        "winRate": round(len(winners) / len(trades) * 100, 1) if trades else 0,
        "trades": [
            {
                "symbol": t["symbol"],
                "entry": str(t["entry_dt"]),
                "entryPrice": round(t["entry_price"], 2),
                "exit": str(t["exit_dt"]),
                "exitPrice": round(t["exit_price"], 2),
                "shares": t["shares"],
                "pnl": round(t["pnl"], 2),
                "pnlPct": round(t["pnl_pct"] * 100, 2),
                "reason": t["reason"],
            }
            for t in trades
        ],
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  Results → {out_path}")


# ── Main ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 backtester.py <config.json> [--filter winners|losers]")
        sys.exit(1)

    config_path = Path(sys.argv[1])
    if not config_path.exists():
        print(f"Config not found: {config_path}")
        sys.exit(1)

    filt = None
    if "--filter" in sys.argv:
        fi = sys.argv.index("--filter")
        if fi + 1 < len(sys.argv):
            filt = sys.argv[fi + 1]

    with open(config_path) as f:
        config = json.load(f)

    print(f"\n  Running: {config.get('name', config_path.stem)}\n")
    trades, capital = backtest(config)
    print_table(trades, config.get("interval", "1d"), filt)
    print_summary(trades, capital, config)

    out_path = Path(config_path).stem + "_results.json"
    save_results(trades, capital, config, out_path)
