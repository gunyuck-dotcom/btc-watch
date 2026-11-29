"""Weekly GOLD structure analysis (XAU, traded on Binance as PAXGUSDT: 1 PAXG = 1 troy ounce).

BTC uses a hand-drawn channel. Gold has no such lines, so its weekly structure is read from
the 20-week and 50-week EMAs (trend), the 26-week range, the all-time high and weekly ATR:

  UPTREND           close > EMA50 and EMA20 > EMA50 and close >= EMA20   -> bias BULL
  UPTREND_PULLBACK  close > EMA50 and EMA20 > EMA50 but close < EMA20    -> bias BULL
  DOWNTREND         close < EMA50 and EMA20 < EMA50                      -> bias BEAR
  RANGE             anything else                                        -> bias NEUTRAL

Two conditional plans (Long / Short), each with trigger, entry zone, SL, TP1-3 and size.
Educational analysis only. It never places orders.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

import numpy as np
import pandas as pd

from .indicators import atr, ema, rsi
from .weekly_div import WEEKLY, find_signals

GOLD_SYMBOL = "PAXGUSDT"
STATE_BIAS = {"UPTREND": "BULL", "UPTREND_PULLBACK": "BULL", "DOWNTREND": "BEAR", "RANGE": "NEUTRAL"}
STATE_TH = {"UPTREND": "ขาขึ้น (เหนือ EMA20W)", "UPTREND_PULLBACK": "ขาขึ้น กำลังย่อ (ระหว่าง EMA20W–EMA50W)",
            "DOWNTREND": "ขาลง (ใต้ EMA50W)", "RANGE": "ไซด์เวย์ / เปลี่ยนเทรนด์"}


def _r(v: float) -> str:
    return f"{v:,.0f}"


def _round(v: float, step: float = 5.0) -> float:
    return float(round(v / step) * step)


def weekly_state(df: pd.DataFrame) -> tuple[str, str]:
    """(state, bias) of the last closed weekly bar."""
    c = df["close"]
    e20, e50 = ema(c, 20), ema(c, 50)
    px, a, b = float(c.iloc[-1]), float(e20.iloc[-1]), float(e50.iloc[-1])
    if px > b and a > b:
        st = "UPTREND" if px >= a else "UPTREND_PULLBACK"
    elif px < b and a < b:
        st = "DOWNTREND"
    else:
        st = "RANGE"
    return st, STATE_BIAS[st]


def bias_series(df: pd.DataFrame) -> pd.Series:
    """Weekly bias per bar (for back-testing the trend filter without look-ahead)."""
    c = df["close"]
    e20, e50 = ema(c, 20), ema(c, 50)
    out = np.where((c > e50) & (e20 > e50), "BULL", np.where((c < e50) & (e20 < e50), "BEAR", "NEUTRAL"))
    s = pd.Series(out, index=df.index)
    s.iloc[:50] = "NEUTRAL"
    return s


def analyse_gold(df: pd.DataFrame, capital: float = 1000.0, risk_pct: float = 1.0) -> dict[str, Any]:
    df = df[["open", "high", "low", "close"]]
    C, H, L = df["close"].values, df["high"].values, df["low"].values
    px = float(C[-1])
    e20s, e50s = ema(df["close"], 20), ema(df["close"], 50)
    e20, e50 = float(e20s.iloc[-1]), float(e50s.iloc[-1])
    a = float(atr(df).iloc[-1])
    r = rsi(df["close"]).values
    ath = float(H.max())
    ath_i = int(H.argmax())
    hi26, lo26 = float(H[-26:].max()), float(L[-26:].min())
    hi13, lo13 = float(H[-13:].max()), float(L[-13:].min())
    state, bias = weekly_state(df)

    # Fibonacci of the last major swing: lowest low of the 3 years before the ATH -> ATH
    lo_i = max(0, ath_i - 156) + int(L[max(0, ath_i - 156): ath_i + 1].argmin())
    fib_lo = float(L[lo_i])
    fib = [{"pct": p, "price": round(ath - (ath - fib_lo) * p / 100, 1)} for p in (23.6, 38.2, 50, 61.8)]

    def plan(side: str, lo: float, hi: float, sl: float, tps: list[float], trigger: str) -> dict[str, Any]:
        entry = (lo + hi) / 2
        risk = abs(entry - sl)
        k = 1 if side == "LONG" else -1
        cand = sorted({_round(t) for t in tps if (t - entry) * k > risk * 0.8}, reverse=(k == -1))
        tps = []
        for t in cand:                      # keep targets at least 0.5R apart
            if not tps or abs(t - tps[-1]) >= 0.5 * risk:
                tps.append(t)
        tps = tps[:3]
        qty = capital * risk_pct / 100 / risk
        return {"side": side, "trigger": trigger, "entry_lo": lo, "entry_hi": hi, "sl": sl,
                "sl_pct": risk / entry * 100, "tps": [(t, abs(t - entry) / risk) for t in tps],
                "qty": qty, "notional": qty * entry, "loss": qty * risk}

    long_tps = [hi26, ath, ath + 1.5 * a, ath + 3 * a]
    short_tps = [lo26, e50 - 2 * a, lo26 - 1.5 * a, fib[2]["price"], fib[3]["price"]]
    if bias == "BULL":
        if px >= e20 - 0.25 * a:      # pullback buy at the 20W EMA
            lo, hi = e20 - 0.5 * a, e20 + 0.25 * a
            trig = f"ย่อมาที่ EMA20W (~{_r(e20)}) แล้ว Weekly ปิดเขียวยืนได้ · ไม่ไล่ราคา"
        else:                           # deeper pullback: buy the 50W EMA
            lo, hi = e50 - 0.25 * a, e50 + 0.5 * a
            trig = f"ย่อลึกมาที่ EMA50W (~{_r(e50)}) แล้ว Weekly ปิดเขียวกลับขึ้น"
        long_p = plan("LONG", lo, hi, lo - 1.0 * a, long_tps, trig)
        s_hi = e50
        short_p = plan("SHORT", e50 - 0.5 * a, s_hi, s_hi + 1.0 * a, short_tps,
                       f"Weekly ปิดหลุด EMA50W (~{_r(e50)}) = เทรนด์ขาขึ้นเสีย · ขายตอนเด้งกลับมาทดสอบ")
        bias_th = "Bullish — เทรนด์ Weekly ยังขึ้น เน้นซื้อตอนย่อ"
    elif bias == "BEAR":
        lo, hi = e20 - 0.25 * a, e20 + 0.5 * a
        short_p = plan("SHORT", lo, hi, hi + 1.0 * a, short_tps,
                       f"เด้งขึ้นมาทดสอบ EMA20W (~{_r(e20)}) แล้วไม่ผ่าน")
        long_p = plan("LONG", e50, e50 + 0.5 * a, e50 - 1.0 * a, long_tps,
                      f"Weekly ปิดกลับเหนือ EMA50W (~{_r(e50)}) = กลับเป็นขาขึ้น")
        bias_th = "Bearish — เทรนด์ Weekly ลง เน้นขายตอนเด้ง"
    else:
        long_p = plan("LONG", max(lo13, e50 - 0.5 * a), max(lo13, e50 - 0.5 * a) + 0.75 * a,
                      max(lo13, e50 - 0.5 * a) - 1.0 * a, long_tps,
                      f"ย่อมาแนวรับกรอบ (~{_r(max(lo13, e50 - 0.5 * a))}) แล้ว Weekly ปิดเขียว")
        short_p = plan("SHORT", hi13 - 0.75 * a, hi13, hi13 + 1.0 * a, short_tps,
                       f"ขึ้นไปชนแนวต้านกรอบ (~{_r(hi13)}) แล้ว Weekly ปิดแดง")
        bias_th = "Neutral — ไซด์เวย์ รอให้หลุดกรอบก่อน"

    last_div = None
    for cfg in (WEEKLY, replace(WEEKLY, rsi_lo=35, rsi_hi=65)):
        sigs = [s for s in find_signals(GOLD_SYMBOL, "gold", df, cfg) if s.mode == "immediate"
                and (df.index[-1] - pd.Timestamp(s.entry_time, tz="UTC")).days <= 400]
        if sigs:
            last_div = sigs[-1]
            break
    div_age = int((df.index[-1] - pd.Timestamp(last_div.entry_time, tz="UTC")).days // 7) if last_div else None
    streak_up = int(next((i for i, (o, c) in enumerate(zip(df["open"].values[::-1], C[::-1])) if c < o), 0))
    streak_dn = int(next((i for i, (o, c) in enumerate(zip(df["open"].values[::-1], C[::-1])) if c >= o), 0))

    return {"date": (df.index[-1] + pd.Timedelta(days=7)).strftime("%Y-%m-%d"), "week_open": df.index[-1].strftime("%Y-%m-%d"),
            "price": px, "rsi": float(r[-1]), "rsi_prev": float(r[-5]), "ema20": e20, "ema50": e50, "atr": a,
            "ath": ath, "ath_date": df.index[ath_i].strftime("%Y-%m-%d"), "from_ath": (px / ath - 1) * 100,
            "hi26": hi26, "lo26": lo26, "state": state, "bias_key": bias, "bias": bias_th,
            "div": last_div, "div_age": div_age, "fib": fib, "fib_lo": fib_lo,
            "long": long_p, "short": short_p, "capital": capital, "risk_pct": risk_pct,
            "green_streak": streak_up, "red_streak": streak_dn,
            "ema20_series": e20s, "ema50_series": e50s}


def format_gold_report(x: dict[str, Any], events: Optional[list[str]] = None, dash_url: str = "") -> tuple[str, str]:
    lines = [f"🥇 GOLD (XAU · PAXGUSDT) Weekly · แท่งที่ปิดเช้าวันจันทร์ {x['date']} 07:00",
             f"ราคา {_r(x['price'])} · RSI {x['rsi']:.0f} ({'↑' if x['rsi'] > x['rsi_prev'] else '↓'} จาก {x['rsi_prev']:.0f} เมื่อ 4 สัปดาห์ก่อน)"
             + (f" · เขียวติดกัน {x['green_streak']} สัปดาห์" if x["green_streak"] >= 3 else "")
             + (f" · แดงติดกัน {x['red_streak']} สัปดาห์" if x["red_streak"] >= 3 else ""),
             f"ATH {_r(x['ath'])} ({x['ath_date']}) · ห่าง ATH {x['from_ath']:+.1f}%",
             "",
             f"โครงสร้าง: {STATE_TH[x['state']]}",
             f"EMA20W ≈ {_r(x['ema20'])} · EMA50W ≈ {_r(x['ema50'])} · กรอบ 26 สัปดาห์ {_r(x['lo26'])}–{_r(x['hi26'])}",
             "Fibo (ย่อจากรอบขึ้นล่าสุด): " + " · ".join(f"{f['pct']}% {_r(f['price'])}" for f in x["fib"])]
    d = x.get("div")
    if d is not None:
        lines.append(f"Divergence ล่าสุด: {'Bullish' if d.side == 'BULL' else 'Bearish'} (RSI {d.rsi1}→{d.rsi2}) เมื่อ {x['div_age']} สัปดาห์ก่อน")
    else:
        lines.append("Divergence: ไม่มีสัญญาณใน 400 วันที่ผ่านมา")
    lines += ["", f"Bias: {x['bias']}", ""]
    for p, emoji in ((x["long"], "🟢"), (x["short"], "🔴")):
        tps = " · ".join(f"TP{i + 1} {_r(t)} ({rr:.1f}R)" for i, (t, rr) in enumerate(p["tps"])) or "TP: ใกล้เกินไป ไม่คุ้ม"
        lines += [f"{emoji} {p['side']}: {p['trigger']}",
                  f"   Entry {_r(p['entry_lo'])}–{_r(p['entry_hi'])} · SL {_r(p['sl'])} ({p['sl_pct']:.1f}%)",
                  f"   {tps}",
                  f"   ขนาด (เสี่ยง {x['risk_pct']:g}% ของ {x['capital']:,.0f}): {p['qty']:.3f} oz ≈ {p['notional']:,.0f} USDT · โดน SL −{p['loss']:,.0f}",
                  ""]
    lines.append("ทองมักวิ่งสวน DXY และ Real yield · จับตา CPI / FOMC")
    if events:
        lines.append("📅 ข่าวสัปดาห์นี้: " + " · ".join(events))
    if dash_url:
        lines.append(f"Dashboard: {dash_url}")
    lines.append("รอแท่ง Weekly ปิดก่อนตัดสินใจเสมอ · ไม่ใช่คำแนะนำการลงทุน")
    title = f"GOLD weekly analysis {x['date']} - {x['state']}"
    return title, "\n".join(lines)
