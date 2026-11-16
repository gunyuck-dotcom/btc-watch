"""Weekly BTC structure analysis (Cutter-style), computed from data every week.

Reads closed weekly candles and produces:
  • channel  : regression lines through recent swing highs / swing lows (log price)
  • position : inside the channel · broke out above · broke down below
  • retest   : whether price is back near the broken line
  • RSI(14) now + the latest weekly divergence (bull/bear) and how old it is
  • two scenarios with trigger, entry zone, SL, TP1–3, R-multiples and position size
Educational analysis only. It never places orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from .indicators import atr, rsi
from .weekly_div import WEEKLY, find_signals

import json
from pathlib import Path

LEVELS_FILE = Path(__file__).resolve().parent.parent / "data" / "btc_levels.json"
# Channel drawn by hand (like on TradingView): two anchor points per line, (date, price).
# Defaults are read off the Cutter Trade BTC 1W chart of 3 Nov 2026. Edit data/btc_levels.json to redraw.
DEFAULT_LEVELS: dict[str, Any] = {
    "upper": [["2026-01-12", 90500], ["2027-01-04", 66000]],
    "lower": [["2025-11-17", 70500], ["2026-12-14", 50500]],
    "note": "Descending channel from the Cutter Trade chart (2026-11-03). Upper = resistance, lower = support.",
}


@dataclass
class Line:
    t0: pd.Timestamp
    p0: float
    t1: pd.Timestamp
    p1: float

    def at(self, t: pd.Timestamp) -> float:
        """Log-linear (a straight line on a log chart, like TradingView's log scale)."""
        f = (t - self.t0) / (self.t1 - self.t0)
        return float(math.exp(math.log(self.p0) + f * (math.log(self.p1) - math.log(self.p0))))

    @property
    def weekly_pct(self) -> float:
        weeks = (self.t1 - self.t0).days / 7
        return ((self.p1 / self.p0) ** (1 / weeks) - 1) * 100


def load_levels() -> tuple[Line, Line, str]:
    data = DEFAULT_LEVELS
    if LEVELS_FILE.exists():
        try:
            data = json.loads(LEVELS_FILE.read_text(encoding="utf-8"))
        except Exception:
            data = DEFAULT_LEVELS
    else:
        LEVELS_FILE.parent.mkdir(parents=True, exist_ok=True)
        LEVELS_FILE.write_text(json.dumps(DEFAULT_LEVELS, indent=2, ensure_ascii=False), encoding="utf-8")

    def mk(pts: list[list[Any]]) -> Line:
        (a, pa), (b, pb) = pts
        return Line(pd.Timestamp(a, tz="UTC"), float(pa), pd.Timestamp(b, tz="UTC"), float(pb))
    return mk(data["upper"]), mk(data["lower"]), data.get("note", "")


def _r(x: float) -> str:
    return f"{x:,.0f}"


def _round_level(x: float) -> float:
    step = 1000 if x < 50_000 else 2000 if x < 100_000 else 5000
    return round(x / step) * step


def analyse(df: pd.DataFrame, capital: float = 1000.0, risk_pct: float = 1.0,
            levels: Optional[tuple[Line, Line, str]] = None) -> dict[str, Any]:
    df = df[["open", "high", "low", "close"]].copy()
    n = len(df) - 1
    C, H, L = df["close"].values, df["high"].values, df["low"].values
    r = rsi(df["close"]).values
    a = float(atr(df).values[-1])
    px = float(C[-1])
    ath = float(H.max())

    # 1) channel from the hand-drawn lines; find the most recent weekly close that broke above the upper line
    up, lo, _note = load_levels() if levels is None else levels
    times = list(df.index)
    upper_now, lower_now = up.at(times[-1]), lo.at(times[-1])
    breakout_i: Optional[int] = None
    for k in range(n, 0, -1):
        if C[k] > up.at(times[k]) and C[k - 1] <= up.at(times[k - 1]):
            breakout_i = k
            break
    start = max(0, n - 70)
    if px > upper_now:
        position = "ABOVE"
    elif px < lower_now:
        position = "BELOW"
    else:
        position = "INSIDE"
    dist_upper = (px / upper_now - 1) * 100

    # 2) levels
    recent_hi = float(H[-20:].max())
    recent_lo = float(L[-20:].min())
    base = float(L[breakout_i - 3: breakout_i + 1].min()) if breakout_i else recent_lo
    channel_lows = float(L[start:breakout_i].min()) if breakout_i and breakout_i > start else float(L[start:].min())

    # 3) divergence
    # strict rules first (RSI 30/70, as in the research); fall back to a looser read (35/65) for context
    from dataclasses import replace as _replace
    last_div = None
    for cfg in (WEEKLY, _replace(WEEKLY, rsi_lo=35, rsi_hi=65)):
        sigs = [s for s in find_signals("BTCUSDT", "btc", df[["open", "high", "low", "close"]], cfg)
                if s.mode == "immediate"
                and (df.index[-1] - pd.Timestamp(s.entry_time, tz="UTC")).days <= 400]
        if sigs:
            last_div = sigs[-1]
            break
    div_age = None
    if last_div:
        div_age = int((df.index[-1] - pd.Timestamp(last_div.entry_time, tz="UTC")).days // 7)

    # 4) scenarios
    def plan(side: str, entry_lo: float, entry_hi: float, sl: float, tps: list[float], trigger: str) -> dict[str, Any]:
        entry = (entry_lo + entry_hi) / 2
        risk = abs(entry - sl)
        k = 1 if side == "LONG" else -1
        tps = [t for t in tps if (t - entry) * k > risk * 0.8][:3]
        qty = capital * risk_pct / 100 / risk
        return {"side": side, "trigger": trigger, "entry_lo": entry_lo, "entry_hi": entry_hi, "sl": sl,
                "sl_pct": risk / entry * 100, "tps": [(t, abs(t - entry) / risk) for t in tps],
                "qty": qty, "notional": qty * entry, "loss": qty * risk}

    if position == "ABOVE":
        state = "BREAKOUT_RETEST" if dist_upper < 12 else "BREAKOUT_EXTENDED"
        zone_lo, zone_hi = upper_now * 0.99, max(upper_now * 1.06, px * 1.005) if dist_upper < 12 else upper_now * 1.06
        long_sl = min(upper_now * 0.95, zone_lo - 1.0 * a * 0.5)
        long_p = plan("LONG", zone_lo, zone_hi, long_sl,
                      sorted({_round_level(recent_hi), 100_000.0, _round_level(ath)}),
                      "Weekly ปิดเขียวในหรือเหนือโซน Retest (เส้นกรอบบนกลายเป็นแนวรับ)")
        short_p = plan("SHORT", upper_now * 0.95, upper_now * 0.98, upper_now * 1.04,
                       sorted({_round_level(base), _round_level(channel_lows), _round_level(lower_now or channel_lows * 0.9)},
                              reverse=True),
                       f"Weekly ปิดต่ำกว่า {_r(upper_now * 0.97)} (กลับเข้ากรอบ = Breakout หลอก)")
        bias = "Neutral → Bullish ตราบที่ยืนเหนือเส้นกรอบบน" if state == "BREAKOUT_RETEST" else "Bullish (วิ่งห่างเส้นแล้ว รอย่อ ไม่ไล่ราคา)"
    elif position == "INSIDE" and breakout_i is not None and n - breakout_i <= 30 \
            and (C[breakout_i:n] > np.array([up.at(times[k]) for k in range(breakout_i, n)])).any():
        # broke out, then closed back inside the channel = failed breakout (bull trap)
        state = "FAILED_BREAKOUT"
        short_p = plan("SHORT", upper_now * 0.965, upper_now * 0.995, upper_now * 1.05,
                       sorted({_round_level(base), _round_level(channel_lows), _round_level(lower_now)}, reverse=True),
                       f"ราคาเด้งขึ้นมาทดสอบเส้นกรอบบนจากด้านล่าง ({_r(upper_now * 0.965)}–{_r(upper_now * 0.995)}) แล้วไม่ผ่าน")
        long_p = plan("LONG", upper_now * 1.01, upper_now * 1.04, upper_now * 0.95,
                      sorted({_round_level(recent_hi), 100_000.0, _round_level(ath)}),
                      f"Weekly ปิดกลับเหนือ {_r(upper_now * 1.01)} (ยึดเส้นคืนได้)")
        bias = "Bearish — Breakout หลอก (ปิดกลับเข้ากรอบขาลง)"
    elif position == "INSIDE":
        state = "IN_CHANNEL"
        long_p = plan("LONG", upper_now * 1.01, upper_now * 1.04, upper_now * 0.95,
                      sorted({_round_level(recent_hi), 100_000.0, _round_level(ath)}),
                      f"Weekly ปิดเหนือ {_r(upper_now * 1.01)} (ทะลุกรอบบน)")
        short_p = plan("SHORT", (lower_now or recent_lo) * 0.96, (lower_now or recent_lo) * 0.99,
                       (lower_now or recent_lo) * 1.05, sorted({_round_level((lower_now or recent_lo) * 0.85),
                                                                 _round_level((lower_now or recent_lo) * 0.75)}, reverse=True),
                       f"Weekly ปิดต่ำกว่า {_r((lower_now or recent_lo) * 0.99)} (หลุดกรอบล่าง)")
        bias = "Neutral (ยังอยู่ในกรอบขาลง รอทะลุ)"
    else:
        state = "BREAKDOWN"
        long_p = plan("LONG", lower_now * 1.0, lower_now * 1.04, lower_now * 0.94,
                      sorted({_round_level(upper_now), _round_level(recent_hi)}),
                      f"Weekly ปิดกลับเหนือ {_r(lower_now)} (หลุดหลอก)")
        short_p = plan("SHORT", px * 0.99, px * 1.02, recent_hi if recent_hi < px * 1.15 else px * 1.08,
                       sorted({_round_level(px * 0.85), _round_level(px * 0.75)}, reverse=True),
                       "ต่อเนื่องจากการหลุดกรอบล่าง ขายเมื่อเด้งเข้าใกล้เส้นที่หลุด")
        bias = "Bearish (หลุดกรอบล่าง)"

    return {"date": (df.index[-1] + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),   # weekly candle CLOSE date
            "week_open": df.index[-1].strftime("%Y-%m-%d"), "price": px, "rsi": float(r[-1]), "rsi_prev": float(r[-5]),
            "ath": ath, "upper": upper_now, "lower": lower_now, "upper_wk_pct": up.weekly_pct,
            "upper_next": up.at(times[-1] + pd.Timedelta(weeks=1)),
            "position": position, "state": state, "dist_upper": dist_upper, "breakout_date":
            df.index[breakout_i].strftime("%Y-%m-%d") if breakout_i else None, "recent_hi": recent_hi,
            "recent_lo": recent_lo, "base": base, "bias": bias, "div": last_div, "div_age": div_age,
            "long": long_p, "short": short_p, "capital": capital, "risk_pct": risk_pct,
            "red_streak": int(next((i for i, (o, c) in enumerate(zip(df["open"].values[::-1], C[::-1])) if c >= o), 0))}


def format_report(x: dict[str, Any], events: Optional[list[str]] = None) -> tuple[str, str]:
    pos_th = {"ABOVE": "เหนือกรอบขาลง (Breakout แล้ว)", "INSIDE": "อยู่ในกรอบขาลง", "BELOW": "หลุดกรอบล่าง"}
    lines = [f"📊 BTCUSDT Weekly · แท่งที่ปิดเช้าวันจันทร์ {x['date']} 07:00",
             f"ราคา {_r(x['price'])} · RSI {x['rsi']:.0f} ({'↑' if x['rsi'] > x['rsi_prev'] else '↓'} จาก {x['rsi_prev']:.0f} เมื่อ 4 สัปดาห์ก่อน)"
             + (f" · แดงติดกัน {x['red_streak']} สัปดาห์" if x["red_streak"] >= 3 else ""),
             "",
             f"โครงสร้าง: {pos_th[x['position']]}"
             + (f" ตั้งแต่ {x['breakout_date']}" if x["breakout_date"] and x["position"] == "ABOVE" else ""),
             f"เส้นกรอบบนสัปดาห์นี้ ≈ {_r(x['upper'])} → สัปดาห์หน้า ≈ {_r(x['upper_next'])} (ราคาห่าง {x['dist_upper']:+.1f}%)"
             + (f" · กรอบล่าง ≈ {_r(x['lower'])}" if x["lower"] else "")]
    if x["state"] == "BREAKOUT_RETEST":
        lines.append("➡️ กำลัง Retest เส้นที่ทะลุ = จุดตัดสินใจ")
    elif x["state"] == "FAILED_BREAKOUT":
        lines.append(f"⚠️ Breakout หลอก: เคยทะลุขึ้นเมื่อ {x['breakout_date']} แต่ตอนนี้ปิดกลับเข้ากรอบ")
    d = x["div"]
    if d is not None:
        kind = "Bullish" if d.side == "BULL" else "Bearish"
        lines.append(f"Divergence ล่าสุด: {kind} (RSI {d.rsi1}→{d.rsi2}, จุด {d.p1[:10]} → {d.p2[:10]}) เมื่อ {x['div_age']} สัปดาห์ก่อน")
    else:
        lines.append("Divergence: ไม่พบใน 1 ปีล่าสุด")
    lines += ["", f"Bias: {x['bias']}"]
    L, S, px = x["long"], x["short"], x["price"]
    if x["state"] == "BREAKOUT_RETEST":
        todo = (f"ราคาอยู่ในโซน Long แล้ว → รอแท่ง Weekly ปิดเขียวก่อนเข้า · ถ้าปิดต่ำกว่า {_r(S['entry_hi'])} ยกเลิก Long แล้วดูฝั่ง Short"
                if L["entry_lo"] <= px <= L["entry_hi"] else
                f"รอราคาย่อมาโซน {_r(L['entry_lo'])}–{_r(L['entry_hi'])} แล้วดูว่ายืนได้ไหม")
    elif x["state"] == "BREAKOUT_EXTENDED":
        todo = f"ห้ามไล่ราคา · ตั้งเตือนที่ {_r(L['entry_hi'])} แล้วรอ Retest"
    elif x["state"] == "FAILED_BREAKOUT":
        todo = (f"แผน Long ถูกยกเลิก (ปิดหลุดเส้น) · ถ้ามี Long ค้างให้ออกตาม SL · "
                f"Short เมื่อเด้งขึ้นมา {_r(S['entry_lo'])}–{_r(S['entry_hi'])} แล้วไม่ผ่าน · ไม่ต้องรีบ")
    elif x["state"] == "IN_CHANNEL":
        todo = f"ยังไม่มีจุดเข้า · Long เมื่อ Weekly ปิดเหนือ {_r(L['entry_lo'])} · Short เมื่อปิดต่ำกว่า {_r(S['entry_hi'])}"
    else:
        todo = f"โครงสร้างขาลง · ไม่ Long จนกว่า Weekly ปิดกลับเหนือ {_r(L['entry_lo'])}"
    lines += [f"👉 สัปดาห์นี้: {todo}"]
    for key, icon in (("long", "🟢"), ("short", "🔴")):
        p = x[key]
        tps = " · ".join(f"TP{i + 1} {_r(t)} ({rr:.1f}R)" for i, (t, rr) in enumerate(p["tps"])) or "—"
        lines += ["", f"{icon} {p['side']}: {p['trigger']}",
                  f"   Entry {_r(p['entry_lo'])}–{_r(p['entry_hi'])} · SL {_r(p['sl'])} ({p['sl_pct']:.1f}%)",
                  f"   {tps}",
                  f"   ขนาด (เสี่ยง {x['risk_pct']:g}% ของ {_r(x['capital'])}): {p['qty']:.4f} BTC ≈ {_r(p['notional'])} USDT · โดน SL −{_r(p['loss'])}"]
    if events:
        lines += ["", "⚠️ ข่าวสัปดาห์นี้: " + " · ".join(events)]
    lines += ["", "รอแท่ง Weekly ปิดก่อนตัดสินใจเสมอ · ไม่ใช่คำแนะนำการลงทุน"]
    title = f"BTC weekly analysis {x['date']} - {x['state']}"
    return title, "\n".join(lines)


def upcoming_events(days: int = 8) -> list[str]:
    try:
        from datetime import datetime, timedelta, timezone

        from .learning.macro import load_events
        now = datetime.now(timezone.utc)
        out = []
        for e in load_events():
            if now <= e.at <= now + timedelta(days=days):
                bkk = e.at + timedelta(hours=7)
                out.append(f"{e.type} {bkk:%d/%m %H:%M}")
        return out
    except Exception:
        return []
