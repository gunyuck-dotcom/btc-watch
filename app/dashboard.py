"""Build the 'BTC Watch Brain' dashboard: one self-contained HTML page with the latest data embedded.

Runs after each scan (GitHub Actions). Writes data/dashboard.json and docs/index.html.
No network calls except Binance public klines. Educational only, never places orders.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .btc_report import analyse, load_levels
from .btc_watch import DATA, ROOT, STUDY_DAYS, load_env, load_state, klines
from .indicators import rsi

TEMPLATE = Path(__file__).resolve().parent / "dashboard_template.html"
OUT_HTML = ROOT / "docs" / "index.html"
OUT_JSON = DATA / "dashboard.json"

# Extra reference levels (override in data/btc_levels.json with "fib" and "zones")
FIB_ANCHORS = [15487.40, 126596.42]          # 2022 low -> 2025 high (Cutter, linear)
ZONES = [{"name": "Cutter 54–59k", "lo": 54000, "hi": 59000}]


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else round(v, 2)
    except Exception:
        return None


def _extras() -> tuple[list[float], list[dict[str, Any]]]:
    p = DATA / "btc_levels.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d.get("fib", FIB_ANCHORS), d.get("zones", ZONES)
    except Exception:
        return FIB_ANCHORS, ZONES


def equity_curve(trades: list[dict[str, Any]], capital: float, risk_pct: float, started: str) -> list[list[Any]]:
    eq, pts = capital, [[started[:16].replace("T", " "), capital]]
    for t in sorted([t for t in trades if t["status"] == "CLOSED" and t.get("aligned", True)], key=lambda t: t["exit_time"]):
        eq += capital * risk_pct / 100 * t["R"]
        pts.append([t["exit_time"], round(eq, 2)])
    return pts


def group_stats(ts: list[dict[str, Any]]) -> dict[str, Any]:
    rs = np.array([t["R"] for t in ts if t["status"] == "CLOSED"], dtype=float)
    if not len(rs):
        return {"n": 0, "wins": 0, "losses": 0, "totalR": 0.0, "pf": None, "win": None}
    pf = rs[rs > 0].sum() / -rs[rs < 0].sum() if (rs < 0).any() else None
    return {"n": int(len(rs)), "wins": int((rs > 0).sum()), "losses": int((rs <= 0).sum()),
            "totalR": round(float(rs.sum()), 2), "pf": _f(pf), "win": round(float((rs > 0).mean() * 100))}


def build(weekly: pd.DataFrame, h4: pd.DataFrame) -> dict[str, Any]:
    env = load_env()
    st = load_state()
    cap = float(env.get("BTC_CAPITAL_USDT", 1000))
    risk = float(env.get("BTC_RISK_PCT", 1.0))
    now = datetime.now(timezone.utc)

    w = weekly[["open", "high", "low", "close"]]
    closed_w = w.iloc[:-1] if len(w) and w.index[-1] + pd.Timedelta(days=7) > now else w
    x = analyse(closed_w, capital=cap, risk_pct=risk)
    r = rsi(w["close"]).values
    up, lo, _ = load_levels()
    view = w.iloc[-90:]
    fut = pd.date_range(view.index[-1], periods=15, freq="7D", tz="UTC")[1:]
    times = list(view.index) + list(fut)

    fib_lo, fib_hi = _extras()[0]
    fib = [{"pct": p, "price": round(fib_hi - (fib_hi - fib_lo) * p / 100, 2)} for p in (23.6, 38.2, 50, 61.8, 78.6)]
    d = x.get("div")
    div = None
    if d is not None:
        div = {"side": d.side, "p1": str(d.p1), "p2": str(d.p2), "rsi1": _f(d.rsi1), "rsi2": _f(d.rsi2)}

    trades = st.get("trades", [])
    started = st.get("started_at", now.isoformat())
    day = (now - datetime.fromisoformat(started)).days
    c4 = h4["close"]
    price = float(c4.iloc[-1])
    chg24 = (price / float(c4.iloc[-7]) - 1) * 100 if len(c4) > 7 else 0.0

    def plan(p: dict[str, Any]) -> dict[str, Any]:
        return {"side": p["side"], "trigger": p["trigger"], "lo": _f(p["entry_lo"]), "hi": _f(p["entry_hi"]), "sl": _f(p["sl"]),
                "sl_pct": _f(p["sl_pct"]), "tps": [[_f(a), _f(b)] for a, b in p["tps"]], "qty": round(float(p["qty"]), 5),
                "notional": _f(p["notional"]), "loss": _f(p["loss"])}

    return {
        "generated_at": now.strftime("%Y-%m-%d %H:%M"),
        "last_run": (st.get("last_run") or now.isoformat())[:16].replace("T", " "),
        "started_at": started[:10], "day": day, "study_days": STUDY_DAYS, "scans": st.get("scans", 0),
        "seen": len(st.get("seen", [])), "capital": cap, "risk_pct": risk, "max_lev": float(env.get("BTC_MAX_LEVERAGE", 3)),
        "price": round(price, 2), "chg24": round(chg24, 2),
        "h4": [[t.strftime("%Y-%m-%d %H:%M"), _f(v)] for t, v in c4.iloc[-180:].items()],
        "weekly": {
            "candles": [[t.strftime("%Y-%m-%d"), _f(o), _f(h), _f(l), _f(c)] for t, (o, h, l, c) in view.iterrows()],
            "rsi": [_f(v) for v in r[-len(view):]],
            "upper": [[t.strftime("%Y-%m-%d"), _f(up.at(t))] for t in times],
            "lower": [[t.strftime("%Y-%m-%d"), _f(lo.at(t))] for t in times],
            "state": x["state"], "bias": x["bias"], "bias_key": st.get("weekly_bias", {}).get("bias", "NEUTRAL"),
            "close_date": x["date"], "close": _f(x["price"]), "rsi_now": _f(x["rsi"]), "red_streak": x["red_streak"],
            "upper_now": _f(x["upper"]), "lower_now": _f(x["lower"]), "upper_next": _f(x["upper_next"]),
            "breakout_date": x.get("breakout_date"), "div": div, "div_age": x.get("div_age"),
            "long": plan(x["long"]), "short": plan(x["short"]),
        },
        "fib": fib, "zones": _extras()[1],
        "trades": [{k: (_f(v) if isinstance(v, float) else v) for k, v in t.items()
                    if k in ("id", "tf", "side", "mode", "entry_time", "entry", "sl0", "sl", "exit", "exit_time", "R", "mfe_R",
                             "status", "aligned", "weekly_state", "rsi1", "rsi2", "be")} for t in trades][-60:],
        "stats": {"all": group_stats(trades), "aligned": group_stats([t for t in trades if t.get("aligned", True)]),
                  "filtered": group_stats([t for t in trades if not t.get("aligned", True)])},
        "open": sum(t["status"] == "OPEN" for t in trades),
        "equity": equity_curve(trades, cap, risk, started),
        "log": st.get("log", [])[-80:],
        "events": _events(),
    }


def _events() -> list[dict[str, str]]:
    try:
        from datetime import timedelta

        from .learning.macro import load_events
        now = datetime.now(timezone.utc)
        return [{"type": e.type, "at": (e.at + timedelta(hours=7)).strftime("%d %b %H:%M"), "note": getattr(e, "note", "") or ""}
                for e in load_events() if now <= e.at <= now + timedelta(days=21)][:6]
    except Exception:
        return []


def render(data: dict[str, Any]) -> str:
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/{}", blob)


def main() -> None:
    weekly = klines("1w", limit=1000)
    h4 = klines("4h", limit=300)
    data = build(weekly, h4)
    OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render(data), encoding="utf-8")
    print(f"dashboard written: {OUT_HTML} ({OUT_HTML.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
