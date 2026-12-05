"""Build the 'Watch Brain' dashboard (BTC + GOLD): one self-contained HTML page with the latest data embedded.

Runs after each scan (GitHub Actions). Writes data/dashboard.json and docs/index.html (GitHub Pages).
Only Binance public klines are fetched. Educational only, never places orders.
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
from .btc_watch import DATA, ROOT, STUDY_DAYS, klines, load_env
from .btc_watch import load_state as load_btc_state
from .indicators import rsi

TEMPLATE = Path(__file__).resolve().parent / "dashboard_template.html"
OUT_HTML = ROOT / "docs" / "index.html"
OUT_JSON = DATA / "dashboard.json"

FIB_ANCHORS = [15487.40, 126596.42]          # BTC 2022 low -> 2025 high (Cutter, linear)
ZONES = [{"name": "Cutter 54–59k", "lo": 54000, "hi": 59000}]
BTC_STATE_TH = {"FAILED_BREAKOUT": "Breakout หลอก · ขาลง", "BREAKDOWN": "หลุดกรอบล่าง · ขาลง", "IN_CHANNEL": "อยู่ในกรอบ · กลาง",
                "BREAKOUT_RETEST": "ทะลุกรอบ · Retest", "BREAKOUT_EXTENDED": "ทะลุกรอบ · วิ่งแล้ว"}
GOLD_STATE_TH = {"UPTREND": "ขาขึ้น · เหนือ EMA20W", "UPTREND_PULLBACK": "ขาขึ้น · กำลังย่อ", "DOWNTREND": "ขาลง · ใต้ EMA50W",
                 "RANGE": "ไซด์เวย์"}


def _f(x: Any, nd: int = 2) -> Optional[float]:
    try:
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else round(v, nd)
    except Exception:
        return None


def _extras() -> tuple[list[float], list[dict[str, Any]]]:
    try:
        d = json.loads((DATA / "btc_levels.json").read_text(encoding="utf-8"))
        return d.get("fib", FIB_ANCHORS), d.get("zones", ZONES)
    except Exception:
        return FIB_ANCHORS, ZONES


def _state(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def group_stats(ts: list[dict[str, Any]]) -> dict[str, Any]:
    rs = np.array([t["R"] for t in ts if t["status"] == "CLOSED" and t.get("R") is not None], dtype=float)
    if not len(rs):
        return {"n": 0, "wins": 0, "losses": 0, "totalR": 0.0, "pf": None, "win": None}
    pf = rs[rs > 0].sum() / -rs[rs < 0].sum() if (rs < 0).any() else None
    return {"n": int(len(rs)), "wins": int((rs > 0).sum()), "losses": int((rs <= 0).sum()),
            "totalR": round(float(rs.sum()), 2), "pf": _f(pf), "win": round(float((rs > 0).mean() * 100))}


def _plan(p: dict[str, Any], nd: int) -> dict[str, Any]:
    return {"side": p["side"], "trigger": p["trigger"], "lo": _f(p["entry_lo"], nd), "hi": _f(p["entry_hi"], nd),
            "sl": _f(p["sl"], nd), "sl_pct": _f(p["sl_pct"]), "tps": [[_f(a, nd), _f(b)] for a, b in p["tps"]],
            "qty": round(float(p["qty"]), 5), "notional": _f(p["notional"]), "loss": _f(p["loss"])}


def _div(d: Any) -> Optional[dict[str, Any]]:
    if d is None:
        return None
    return {"side": d.side, "p1": str(d.p1), "p2": str(d.p2), "rsi1": _f(d.rsi1), "rsi2": _f(d.rsi2)}


def _trades(st: dict[str, Any], asset: str) -> list[dict[str, Any]]:
    keep = ("id", "tf", "side", "mode", "entry_time", "entry", "sl0", "sl", "exit", "exit_time", "R", "mfe_R",
            "status", "aligned", "weekly_state", "rsi1", "rsi2", "be")
    return [{**{k: (_f(v) if isinstance(v, float) else v) for k, v in t.items() if k in keep}, "asset": asset}
            for t in st.get("trades", [])]


def _common(st: dict[str, Any], h4: pd.DataFrame, w: pd.DataFrame, nd: int) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    c4 = h4["close"]
    price = float(c4.iloc[-1])
    view = w.iloc[-90:]
    r = rsi(w["close"]).values
    started = st.get("started_at") or now.isoformat()
    trades = st.get("trades", [])
    return {
        "price": _f(price, nd), "chg24": _f((price / float(c4.iloc[-7]) - 1) * 100 if len(c4) > 7 else 0.0),
        "spark": [_f(v, nd) for v in c4.iloc[-42:].values],
        "candles": [[t.strftime("%Y-%m-%d"), _f(o, nd), _f(h, nd), _f(l, nd), _f(c, nd)] for t, (o, h, l, c) in view.iterrows()],
        "rsi": [_f(v) for v in r[-len(view):]],
        "started": started[:10], "day": (now - datetime.fromisoformat(started)).days, "scans": st.get("scans", 0),
        "seen": len(st.get("seen", [])), "open": sum(t["status"] == "OPEN" for t in trades),
        "stats": {"aligned": group_stats([t for t in trades if t.get("aligned", True)]),
                  "filtered": group_stats([t for t in trades if not t.get("aligned", True)])},
        "bias_key": st.get("weekly_bias", {}).get("bias", "NEUTRAL"),
    }


def build_btc(w: pd.DataFrame, h4: pd.DataFrame, cap: float, risk: float) -> dict[str, Any]:
    st = load_btc_state()
    w = w[["open", "high", "low", "close"]]
    x = analyse(w, capital=cap, risk_pct=risk)
    up, lo, _ = load_levels()
    view = w.iloc[-90:]
    fut = pd.date_range(view.index[-1], periods=15, freq="7D", tz="UTC")[1:]
    times = list(view.index) + list(fut)
    fib_lo, fib_hi = _extras()[0]
    a = _common(st, h4, w, 0)
    a.update({
        "key": "btc", "name": "Bitcoin", "sym": "BTCUSDT", "unit": "BTC", "nd": 0, "icon": "₿",
        "state": x["state"], "state_th": BTC_STATE_TH.get(x["state"], x["state"]), "bias": x["bias"],
        "close_date": x["date"], "close": _f(x["price"], 0), "rsi_now": _f(x["rsi"]), "red_streak": x["red_streak"],
        "overlays": [{"name": "กรอบบน", "color": "violet", "future": len(view) - 1, "pts": [_f(up.at(t), 0) for t in times]},
                     {"name": "กรอบล่าง", "color": "violet", "future": len(view) - 1, "pts": [_f(lo.at(t), 0) for t in times]}],
        "ahead": len(fut), "zones": _extras()[1],
        "fib": [{"pct": p, "price": round(fib_hi - (fib_hi - fib_lo) * p / 100)} for p in (23.6, 38.2, 50, 61.8, 78.6)],
        "div": _div(x.get("div")), "div_age": x.get("div_age"),
        "long": _plan(x["long"], 0), "short": _plan(x["short"], 0),
        "levels": [["กรอบบนสัปดาห์นี้", _f(x["upper"], 0)], ["กรอบล่าง", _f(x["lower"], 0)],
                   ["ATH", _f(x["ath"], 0)], ["Fibo 61.8%", round(fib_hi - (fib_hi - fib_lo) * 0.618)]],
        "filter_rule": "กรอบขาลงจากกราฟ Cutter: Breakout หลอก/หลุดกรอบ = ขาลง (ไม่รับ Long) · ทะลุกรอบ = ขาขึ้น (ไม่รับ Short)",
        "trades": _trades(st, "BTC"),
    })
    return a


def build_gold(w: pd.DataFrame, h4: pd.DataFrame, cap: float, risk: float) -> dict[str, Any]:
    from .gold_report import analyse_gold
    st = _state(DATA / "gold_watch_state.json")
    w = w[["open", "high", "low", "close"]]
    x = analyse_gold(w, capital=cap, risk_pct=risk)
    view = w.iloc[-90:]
    a = _common(st, h4, w, 1)
    if not st:
        a["bias_key"] = x["bias_key"]
    a.update({
        "key": "gold", "name": "Gold", "sym": "PAXGUSDT ≈ XAU/USD", "unit": "oz", "nd": 1, "icon": "Au",
        "state": x["state"], "state_th": GOLD_STATE_TH.get(x["state"], x["state"]), "bias": x["bias"],
        "close_date": x["date"], "close": _f(x["price"], 1), "rsi_now": _f(x["rsi"]), "red_streak": x["red_streak"],
        "overlays": [{"name": "EMA20W", "color": "cyan", "future": None, "pts": [_f(v, 1) for v in x["ema20_series"].iloc[-len(view):]]},
                     {"name": "EMA50W", "color": "violet", "future": None, "pts": [_f(v, 1) for v in x["ema50_series"].iloc[-len(view):]]}],
        "ahead": 6, "zones": [],
        "fib": x["fib"], "div": _div(x.get("div")), "div_age": x.get("div_age"),
        "long": _plan(x["long"], 1), "short": _plan(x["short"], 1),
        "levels": [["EMA20W", _f(x["ema20"], 1)], ["EMA50W", _f(x["ema50"], 1)], ["ATH", _f(x["ath"], 1)],
                   ["ห่าง ATH", f"{x['from_ath']:+.1f}%"], ["กรอบ 26W", f"{x['lo26']:,.0f}–{x['hi26']:,.0f}"]],
        "filter_rule": "EMA20W/50W: เหนือทั้งคู่ = ขาขึ้น (ไม่รับ Short) · ใต้ทั้งคู่ = ขาลง (ไม่รับ Long)",
        "trades": _trades(st, "GOLD"),
        "pending": not st,
    })
    return a


def equity_curve(trades: list[dict[str, Any]], capital: float, risk_pct: float, started: str) -> list[list[Any]]:
    eq, pts = capital, [[started, capital]]
    for t in sorted([t for t in trades if t["status"] == "CLOSED" and t.get("aligned", True) and t.get("R") is not None],
                    key=lambda t: t["exit_time"]):
        eq += capital * risk_pct / 100 * t["R"]
        pts.append([t["exit_time"], round(eq, 2)])
    return pts


def _events() -> list[dict[str, str]]:
    try:
        from datetime import timedelta

        from .learning.macro import load_events
        now = datetime.now(timezone.utc)
        return [{"type": e.type, "at": (e.at + timedelta(hours=7)).strftime("%d %b %H:%M"), "note": e.note or ""}
                for e in load_events() if now <= e.at <= now + timedelta(days=21)][:6]
    except Exception:
        return []


def build(btc_w: pd.DataFrame, btc_h4: pd.DataFrame, gold_w: Optional[pd.DataFrame], gold_h4: Optional[pd.DataFrame]) -> dict[str, Any]:
    env = load_env()
    cap = float(env.get("BTC_CAPITAL_USDT", 1000))
    risk = float(env.get("BTC_RISK_PCT", 1.0))
    now = datetime.now(timezone.utc)
    assets = {"btc": build_btc(btc_w, btc_h4, cap, risk)}
    try:                                   # Cutter checklist on live weekly data (incl. the forming week)
        from .cutter import evaluate
        from .div_now import live
        wv = live("BTCUSDT", "1w", 1000)
        ev = evaluate(wv, float(assets["btc"]["price"]), closed_only=False)
        assets["btc"]["cutter"] = {"items": ev["items"], "passed": ev["passed"], "fib786": round(ev["fib786"]),
                                   "zone": list(ev["zone"]), "in_zone": ev["in_zone"], "dist": round(ev["dist_fib"], 1),
                                   "div_ok": ev["div_ok"], "live": ev["live"]}
    except Exception as e:
        print("cutter checklist failed:", e)
    if gold_w is not None and gold_h4 is not None:
        try:
            assets["gold"] = build_gold(gold_w, gold_h4, cap, risk)
        except Exception as e:  # gold must never break the BTC dashboard
            print("gold dashboard failed:", e)
    bst, gst = load_btc_state(), _state(DATA / "gold_watch_state.json")
    logs = [{**l, "a": "BTC"} for l in bst.get("log", [])] + [{**l, "a": "GOLD"} for l in gst.get("log", [])]
    logs = sorted(logs, key=lambda l: l["t"])[-120:]
    trades = [t for a in assets.values() for t in a["trades"]]
    started = min([s for s in (bst.get("started_at"), gst.get("started_at")) if s] or [now.isoformat()])[:16].replace("T", " ")
    eq = equity_curve(trades, cap, risk, started)
    peak, mdd = cap, 0.0
    for _, v in eq:
        peak = max(peak, v)
        mdd = min(mdd, (v / peak - 1) * 100)
    return {"generated_at": now.strftime("%Y-%m-%d %H:%M"),
            "last_run": (bst.get("last_run") or now.isoformat())[:16].replace("T", " "),
            "capital": cap, "risk_pct": risk, "max_lev": float(env.get("BTC_MAX_LEVERAGE", 3)), "study_days": STUDY_DAYS,
            "assets": assets, "equity": eq, "mdd": round(mdd, 2),
            "stats": {"aligned": group_stats([t for t in trades if t.get("aligned", True)]),
                      "filtered": group_stats([t for t in trades if not t.get("aligned", True)])},
            "log": logs, "events": _events()}


def render(data: dict[str, Any]) -> str:
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/{}", blob)


def main() -> None:
    btc_w, btc_h4 = klines("1w", limit=1000), klines("4h", limit=300)
    gold_w = gold_h4 = None
    try:
        gold_w = klines("1w", limit=1000, symbol="PAXGUSDT", market="spot")
        gold_h4 = klines("4h", limit=300, symbol="PAXGUSDT", market="spot")
    except Exception as e:
        print("gold klines failed:", e)
    data = build(btc_w, btc_h4, gold_w, gold_h4)
    OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render(data), encoding="utf-8")
    print(f"dashboard written: {OUT_HTML} ({OUT_HTML.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
