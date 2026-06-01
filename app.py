#!/usr/bin/env python3
"""Flask web UI for the backtester."""

import json
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from backtester import backtest

app = Flask(__name__, static_folder="static")

CONFIGS_DIR = Path(__file__).parent / "configs"


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/presets")
def list_presets():
    presets = {}
    for f in sorted(CONFIGS_DIR.glob("*.json")):
        with open(f) as fh:
            presets[f.stem] = json.load(fh)
    return jsonify(presets)


@app.route("/api/backtest", methods=["POST"])
def run_backtest():
    config = request.get_json()
    if not config:
        return jsonify({"error": "No config provided"}), 400

    try:
        trades, capital = backtest(config)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    total_pnl = sum(t["pnl"] for t in trades)
    winners = [t for t in trades if t["pnl"] > 0]
    losers = [t for t in trades if t["pnl"] <= 0]

    return jsonify({
        "summary": {
            "strategy": config.get("name", "Backtest"),
            "interval": config.get("interval", "1d"),
            "startDate": config["startDate"],
            "endDate": config["endDate"],
            "initialCapital": capital,
            "finalCapital": round(capital + total_pnl, 2),
            "totalPnl": round(total_pnl, 2),
            "returnPct": round(total_pnl / capital * 100, 2) if capital else 0,
            "totalTrades": len(trades),
            "winners": len(winners),
            "losers": len(losers),
            "winRate": round(len(winners) / len(trades) * 100, 1) if trades else 0,
            "bestTrade": round(max(t["pnl"] for t in winners), 2) if winners else 0,
            "worstTrade": round(min(t["pnl"] for t in losers), 2) if losers else 0,
        },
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
    })


if __name__ == "__main__":
    app.run(debug=True, port=5001)
