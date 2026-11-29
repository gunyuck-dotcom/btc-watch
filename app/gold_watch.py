"""GOLD (XAU via Binance PAXGUSDT) — RSI-divergence alerts + paper study, same rules as the BTC watcher.

    python -m app.gold_watch --once       # one scan (GitHub Actions runs this every hour, after BTC)
    python -m app.gold_watch --analysis   # send the weekly gold structure report now
    python -m app.gold_watch --status

Differences from BTC
  • Symbol PAXGUSDT (spot; 1 PAXG = 1 troy ounce of gold). Prices track XAU/USD closely.
  • Weekly trend filter uses EMA20W / EMA50W (gold has no hand-drawn channel).
  • Separate state file (data/gold_watch_state.json) and separate 90-day study.
Nothing here places orders. Alerts are educational signals, not financial advice.
"""
from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import pandas as pd

from .btc_watch import (BIAS_TH, DATA, STUDY_DAYS, TF, TF_HOURS, TH_MODE, is_aligned, jlog, klines, load_env, log,
                        notify, sig_key, size_hint, stats, update_trade)
from .gold_report import GOLD_SYMBOL, analyse_gold, format_gold_report, weekly_state
from .weekly_div import find_signals

STATE_FILE = DATA / "gold_watch_state.json"
TRADES_CSV = DATA / "gold_watch_trades.csv"
DASH_URL = "https://gunyuck-dotcom.github.io/btc-watch/#gold"
# Back-test (data/research_gold.txt): 1D signals that follow the weekly trend were the only positive slice
# (PF 2.0, n=12); 4H lost in most years. So 4H is tracked as paper only and does not push alerts.
ALERT_TFS = {"1d", "1w"}


def gk(tf: str, limit: int = 1000) -> pd.DataFrame:
    return klines(tf, limit=limit, symbol=GOLD_SYMBOL, market="spot")


def load_state() -> dict[str, Any]:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(st: dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = st.get("trades", [])
    if rows:
        pd.DataFrame(rows).to_csv(TRADES_CSV, index=False, encoding="utf-8-sig")


def run_once() -> None:
    env = load_env()
    st = load_state()
    now = datetime.now(timezone.utc)
    first_run = not st
    if first_run:
        st = {"started_at": now.isoformat(), "seen": [], "trades": [], "last_weekly": "", "final_sent": False, "log": []}
    seen = set(st["seen"])
    started = datetime.fromisoformat(st["started_at"])

    weekly = gk("1w")
    wstate, bias = weekly_state(weekly)
    prev = st.get("weekly_bias", {}).get("state")
    st["weekly_bias"] = {"bias": bias, "state": wstate}
    if prev and prev != wstate:
        jlog(st, "trend", f"GOLD weekly {prev} -> {wstate} ({BIAS_TH[bias]})")
    st["scans"] = st.get("scans", 0) + 1

    for tf, (_, cfg) in TF.items():
        try:
            df = weekly if tf == "1w" else gk(tf)
        except Exception as e:
            log.error("gold klines %s failed: %s", tf, e)
            continue
        for t in st["trades"]:
            if t["status"] == "OPEN" and t["tf"] == tf:
                msg = update_trade(t, df, cfg)
                if msg:
                    jlog(st, "close", f"GOLD #{t['id']} {t['tf']} {t['side']} {t['R']:+.2f}R" + ("" if t.get("aligned", True) else " (filtered)"))
                    if t.get("aligned", True) and not t.get("silent"):
                        notify(env, f"GOLD paper trade closed ({tf})", "🥇 GOLD " + msg, tags="checkered_flag")
        for s in find_signals(GOLD_SYMBOL, "gold", df, cfg):
            key = sig_key(tf, s)
            if key in seen:
                continue
            seen.add(key)
            if first_run or pd.Timestamp(s.entry_time, tz="UTC").to_pydatetime() + timedelta(hours=TF_HOURS[tf]) < started:
                continue
            side = "LONG" if s.side == "BULL" else "SHORT"
            risk = abs(s.entry - s.stop)
            trade = {"id": len(st["trades"]) + 1, "tf": tf, "side": side, "mode": s.mode, "p1": s.p1, "p2": s.p2,
                     "entry_time": s.entry_time, "entry": s.entry, "sl0": s.stop, "sl": s.stop, "risk": risk,
                     "ext": s.entry, "be": False, "bars": 0, "last_bar": s.entry_time, "status": "OPEN",
                     "rsi1": s.rsi1, "rsi2": s.rsi2, "alerted_at": now.isoformat(),
                     "aligned": is_aligned(tf, side, bias), "weekly_state": wstate}
            update_trade(trade, df, cfg)
            st["trades"].append(trade)
            if not trade["aligned"]:
                jlog(st, "filter", f"GOLD #{trade['id']} {tf} {side} {s.mode} @ {s.entry:,.0f} blocked: weekly {wstate}")
                continue
            if tf not in ALERT_TFS:          # research: gold 4H divergence lost money 2021-2025 -> paper only, no push
                trade["silent"] = True
                jlog(st, "enter", f"GOLD #{trade['id']} {tf} {side} {s.mode} @ {s.entry:,.0f} SL {s.stop:,.0f} (paper only, no alert)")
                continue
            jlog(st, "enter", f"GOLD #{trade['id']} {tf} {side} {s.mode} @ {s.entry:,.0f} SL {s.stop:,.0f} · RSI {s.rsi1}->{s.rsi2}")
            emoji = "🟢" if side == "LONG" else "🔴"
            body = (f"🥇 {emoji} {side} GOLD (PAXGUSDT ≈ XAU/USD) · TF {tf.upper()} · {TH_MODE[s.mode]}\n"
                    f"{'Bullish' if side == 'LONG' else 'Bearish'} divergence: RSI {s.rsi1} → {s.rsi2}\n"
                    f"Entry ≈ {s.entry:,.1f} (ปิดแท่ง {s.entry_time} UTC)\n"
                    f"SL {s.stop:,.1f} ({risk / s.entry * 100:.1f}%) · เป้าอ้างอิง 2R {s.entry + (2 if side == 'LONG' else -2) * risk:,.1f}\n"
                    f"บริหาร: ถึง +1R เลื่อน SL ไปทุน แล้ว trailing 3×ATR\n"
                    f"เทรนด์ Weekly: {BIAS_TH[bias]} ({wstate}) ✅ ไปทางเดียวกับเทรนด์ใหญ่\n"
                    f"{size_hint(env, s.entry, s.stop, unit='oz')}\n"
                    f"ราคา PAXG อาจต่างจาก XAU/USD ของโบรกเกอร์เล็กน้อย ให้เทียบระยะ SL เป็น %\n"
                    f"บันทึกเป็น Paper trade GOLD #{trade['id']} แล้ว · ไม่ใช่คำแนะนำการลงทุน")
            notify(env, f"GOLD {side} signal {tf.upper()} ({s.mode})", body, priority="high",
                   tags="green_circle" if side == "LONG" else "red_circle")

    st["seen"] = sorted(seen)
    week = now.strftime("%G-W%V")
    if st.get("last_weekly") != week:
        send_weekly_analysis(env, weekly)
        jlog(st, "weekly", f"GOLD weekly report sent · {wstate}")
        if not first_run:
            day = (now - started).days
            notify(env, "GOLD divergence study - weekly",
                   f"🥇 สัปดาห์ที่ {day // 7 + 1} (วันที่ {day}/{STUDY_DAYS})\n{stats(st['trades'])}", tags="calendar")
        st["last_weekly"] = week
    if not st.get("final_sent") and now - started >= timedelta(days=STUDY_DAYS):
        report = (f"สรุปผลวิจัย 3 เดือน GOLD Divergence ({started:%Y-%m-%d} → {now:%Y-%m-%d})\n{stats(st['trades'])}\n\n"
                  "เกณฑ์ที่ตั้งไว้ล่วงหน้า (วัดกลุ่มตามเทรนด์ Weekly): ผ่านเมื่อ ≥ 10 ไม้ที่ปิดแล้ว และ PF > 1.3 และรวม R > 0")
        (DATA / "gold_study_report.txt").write_text(report, encoding="utf-8")
        notify(env, "GOLD divergence study - 90-day result", report, priority="high", tags="trophy")
        st["final_sent"] = True
    if first_run:
        jlog(st, "trend", f"GOLD watcher started · weekly {wstate}")
        notify(env, "GOLD divergence watch started",
               f"🥇 เริ่มเฝ้าทองคำ (PAXGUSDT 4H / 1D / 1W) แล้ว · วิจัย {STUDY_DAYS} วันถึง {(now + timedelta(days=STUDY_DAYS)):%d %b %Y}\n"
               f"เทรนด์ Weekly ตอนนี้: {BIAS_TH[bias]} ({wstate})", tags="rocket")
    st["last_run"] = now.isoformat()
    save_state(st)
    log.info("gold run ok: %d trades", len(st["trades"]))


def send_weekly_analysis(env: dict[str, str], weekly: Optional[pd.DataFrame] = None) -> str:
    from .btc_report import upcoming_events
    df = weekly if weekly is not None else gk("1w")
    x = analyse_gold(df, capital=float(env.get("BTC_CAPITAL_USDT", 1000)), risk_pct=float(env.get("BTC_RISK_PCT", 1.0)))
    title, body = format_gold_report(x, upcoming_events(), DASH_URL)
    (DATA / "gold_weekly_analysis.txt").write_text(body, encoding="utf-8")
    notify(env, title, body, priority="high", tags="1st_place_medal")
    return body


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--once", action="store_true")
    g.add_argument("--analysis", action="store_true")
    g.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.once:
            run_once()
        elif a.analysis:
            print(send_weekly_analysis(load_env()))
        else:
            st = load_state()
            print(stats(st.get("trades", [])) if st else "Gold watcher has not run yet.")
    except Exception:
        log.error("gold fatal: %s", traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
