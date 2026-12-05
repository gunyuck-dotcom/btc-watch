"""BTCUSDT Futures — RSI-divergence entry alerts + 3-month forward (paper) study.

    python -m app.btc_watch --init        # create a private ntfy topic in .env + send a test push
    python -m app.btc_watch --once        # one scan (Windows Task Scheduler runs this every hour)
    python -m app.btc_watch --backtest    # historical baseline on BTC (4h / 1D / 1W)
    python -m app.btc_watch --status      # print open paper trades + running totals

What it does every run
  1. Downloads closed BTCUSDT candles (Futures 4h / 1D, Spot 1W for longer history).
  2. Looks for regular RSI divergence with the SAME rules used in weekly_div.py
     (bull: lower low + higher RSI low, first RSI ≤ 30 · bear: higher high + lower RSI high, first RSI ≥ 70)
     and the three entry styles: immediate (2nd swing confirmed) · break (neckline close) · third (3rd swing).
  3. A NEW signal → push alert with entry, stop, size suggestion, and opens a PAPER trade.
  4. Paper trades are managed like the research: breakeven at +1R, then 3×ATR trailing stop, max horizon.
  5. Monday: weekly structure analysis (channel / retest / divergence / both scenarios) + study summary push. Day 90: final study report push + data/btc_study_report.txt.
Nothing here places orders. Alerts are educational signals, not financial advice.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import secrets
import sys
import time
import traceback
import urllib.parse
import urllib.request
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .indicators import atr
from .weekly_div import DivConfig, find_signals, print_table, random_baseline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATE_FILE = DATA / "btc_watch_state.json"
TRADES_CSV = DATA / "btc_watch_trades.csv"
LOG_FILE = DATA / "btc_watch.log"
ENV_FILE = ROOT / ".env"
STUDY_DAYS = 90
SYMBOL = "BTCUSDT"

# Bar-count settings per timeframe (≈ same calendar logic as the weekly study)
TF: dict[str, tuple[str, DivConfig]] = {
    "4h": ("futures", DivConfig(k=3, gap_min=6, gap_max=90, confirm_max=42, horizon=180, rsi_hi=70, rsi_lo=30)),
    "1d": ("futures", DivConfig(k=2, gap_min=5, gap_max=90, confirm_max=40, horizon=120, rsi_hi=70, rsi_lo=30)),
    "1w": ("spot", DivConfig()),
}
TF_HOURS = {"4h": 4, "1d": 24, "1w": 168}

# Weekly trend filter: 4H/1D signals that fight the weekly structure are NOT alerted
# (still recorded as paper trades tagged aligned=False so the study can compare both groups).
WEEKLY_BIAS = {"FAILED_BREAKOUT": "BEAR", "BREAKDOWN": "BEAR", "IN_CHANNEL": "NEUTRAL",
               "BREAKOUT_RETEST": "BULL", "BREAKOUT_EXTENDED": "BULL"}
BIAS_TH = {"BEAR": "ขาลง", "BULL": "ขาขึ้น", "NEUTRAL": "กลาง"}


def jlog(st: dict[str, Any], kind: str, text: str) -> None:
    """Decision log shown on the dashboard (every decision gets a reason). Keeps the last 300 lines."""
    st.setdefault("log", []).append({"t": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "kind": kind, "text": text})
    st["log"] = st["log"][-300:]


def weekly_bias(weekly_df: Optional[pd.DataFrame]) -> tuple[str, str]:
    """(bias, weekly state) from the channel analysis of the last closed weekly candle."""
    if weekly_df is None:
        return "NEUTRAL", "UNKNOWN"
    try:
        from .btc_report import analyse
        state = analyse(weekly_df[["open", "high", "low", "close"]])["state"]
        return WEEKLY_BIAS.get(state, "NEUTRAL"), state
    except Exception as e:
        log.error("weekly bias failed: %s", e)
        return "NEUTRAL", "UNKNOWN"


def is_aligned(tf: str, side: str, bias: str) -> bool:
    if tf == "1w" or bias == "NEUTRAL":
        return True
    return not ((bias == "BEAR" and side == "LONG") or (bias == "BULL" and side == "SHORT"))
TH_MODE = {"immediate": "เข้าทันที (เขา/ฐานที่ 2 คอนเฟิร์ม)", "break": "ทะลุแนวคอนเฟิร์ม", "third": "เขา/ฐานที่ 3"}

DATA.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("btc_watch")


# ───────────────────────── env / http ─────────────────────────
def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    env.update({k: v for k, v in os.environ.items() if k.startswith(("NTFY_", "TELEGRAM_", "BTC_")) and v})
    return env


def http_json(url: str, params: Optional[dict[str, Any]] = None, retries: int = 3) -> Any:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    last: Exception = RuntimeError("no attempt")
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "btc-div-watch/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            last = e
            time.sleep(2 * (i + 1))
    raise last


def klines(tf: str, limit: int = 1500, start_ms: Optional[int] = None, symbol: str = SYMBOL,
           market: Optional[str] = None) -> pd.DataFrame:
    market = market or TF[tf][0]
    override = os.getenv("BINANCE_DATA_URL", "").rstrip("/")
    if override:      # e.g. https://data-api.binance.vision (spot data, reachable from US cloud runners)
        base, path, cap = override, "/api/v3/klines", 1000
        limit = min(limit, 1000)
    else:
        base, path, cap = (("https://fapi.binance.com", "/fapi/v1/klines", 1500) if market == "futures"
                           else ("https://api.binance.com", "/api/v3/klines", 1000))
    rows: list[list[Any]] = []
    if start_ms is None:
        rows = http_json(base + path, {"symbol": symbol, "interval": tf, "limit": min(limit, cap)})
    else:
        while True:
            batch = http_json(base + path, {"symbol": symbol, "interval": tf, "limit": cap, "startTime": start_ms})
            if not batch:
                break
            rows += batch
            start_ms = int(batch[-1][6]) + 1
            if len(batch) < cap:
                break
    df = pd.DataFrame({"open": [float(x[1]) for x in rows], "high": [float(x[2]) for x in rows],
                       "low": [float(x[3]) for x in rows], "close": [float(x[4]) for x in rows],
                       "close_ms": [int(x[6]) for x in rows]},
                      index=pd.to_datetime([x[0] for x in rows], unit="ms", utc=True))
    df = df[df["close_ms"] < int(time.time() * 1000)]          # closed candles only
    return df[~df.index.duplicated(keep="last")]


def notify(env: dict[str, str], title: str, body: str, priority: str = "default", tags: str = "chart_with_upwards_trend") -> bool:
    sent = False
    topic = env.get("NTFY_TOPIC", "")
    if topic:
        server = env.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
        try:
            req = urllib.request.Request(f"{server}/{urllib.parse.quote(topic)}", data=body.encode("utf-8"), method="POST",
                                         headers={"Title": title.encode("ascii", "ignore").decode(), "Priority": priority,
                                                  "Tags": tags})
            urllib.request.urlopen(req, timeout=15).read()
            sent = True
        except Exception as e:
            log.error("ntfy failed: %s", e)
    tok, chat = env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")
    if tok and chat:
        try:
            data = json.dumps({"chat_id": chat, "text": f"{title}\n{body}"}).encode()
            req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=data,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=15).read()
            sent = True
        except Exception as e:
            log.error("telegram failed: %s", e)
    log.info("notify(%s): %s | %s", "sent" if sent else "NOT SENT", title, body.replace("\n", " / "))
    return sent


def notify_image(env: dict[str, str], path: Path, title: str, caption: str) -> bool:
    """Push a PNG. ntfy: the file is the request body (shown inline on iPhone). Telegram: sendPhoto."""
    data = path.read_bytes()
    sent = False
    topic = env.get("NTFY_TOPIC", "")
    if topic:
        server = env.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
        try:
            req = urllib.request.Request(f"{server}/{urllib.parse.quote(topic)}", data=data, method="PUT",
                                         headers={"Filename": path.name, "Title": title.encode("ascii", "ignore").decode(),
                                                  "Message": caption.encode("ascii", "ignore").decode(), "Tags": "bar_chart"})
            urllib.request.urlopen(req, timeout=30).read()
            sent = True
        except Exception as e:
            log.error("ntfy image failed: %s", e)
    tok, chat = env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")
    if tok and chat:
        try:
            boundary = "----btcwatch" + secrets.token_hex(8)
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="chat_id"\r\n\r\n{chat}\r\n'.encode(),
                     f'--{boundary}\r\nContent-Disposition: form-data; name="caption"\r\n\r\n{title}\r\n'.encode(),
                     (f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="{path.name}"\r\n'
                      "Content-Type: image/png\r\n\r\n").encode() + data + b"\r\n",
                     f"--{boundary}--\r\n".encode()]
            req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendPhoto", data=b"".join(parts),
                                         headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            urllib.request.urlopen(req, timeout=30).read()
            sent = True
        except Exception as e:
            log.error("telegram photo failed: %s", e)
    log.info("notify_image(%s): %s", "sent" if sent else "NOT SENT", title)
    return sent


# ───────────────────────── state ─────────────────────────
def load_state() -> dict[str, Any]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def save_state(st: dict[str, Any]) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(STATE_FILE)


def sig_key(tf: str, s: Any) -> str:
    return f"{tf}|{s.side}|{s.mode}|{s.p2}"


def size_hint(env: dict[str, str], entry: float, stop: float, unit: str = "BTC") -> str:
    cap = float(env.get("BTC_CAPITAL_USDT", 1000))
    risk_pct = float(env.get("BTC_RISK_PCT", 1.0))
    max_lev = float(env.get("BTC_MAX_LEVERAGE", 3))
    dist = abs(entry - stop)
    qty = cap * risk_pct / 100 / dist
    notional = qty * entry
    note = ""
    if notional > cap * max_lev:
        notional, qty = cap * max_lev, cap * max_lev / entry
        note = f" (จำกัดที่ x{max_lev:g} → เสี่ยงจริง {qty * dist / cap * 100:.2f}%)"
    return (f"ขนาดแนะนำ: {qty:.4f} {unit} ≈ {notional:,.0f} USDT · ใช้ leverage ≈ x{notional / cap:.1f}{note}\n"
            f"ถ้าโดน SL ขาดทุน ≈ {qty * dist:,.0f} USDT ({risk_pct:g}% ของทุน {cap:,.0f})")


# ───────────────────────── paper trades ─────────────────────────
def update_trade(t: dict[str, Any], df: pd.DataFrame, cfg: DivConfig) -> Optional[str]:
    """Advance a paper trade over newly closed bars. Returns a close message if it closed."""
    d = 1 if t["side"] == "LONG" else -1
    a = atr(df).values
    idx = [x.strftime("%Y-%m-%d %H:%M") for x in df.index]
    if t["last_bar"] not in idx:
        start = int(np.searchsorted(df.index.values, np.datetime64(pd.Timestamp(t["last_bar"]).tz_localize(None)), side="right"))
    else:
        start = idx.index(t["last_bar"]) + 1
    H, L, C = df["high"].values, df["low"].values, df["close"].values
    for j in range(start, len(df)):
        t["bars"] += 1
        stop_hit = (L[j] <= t["sl"]) if d == 1 else (H[j] >= t["sl"])
        if stop_hit:
            t.update(status="CLOSED", exit=t["sl"], exit_time=idx[j], R=round((t["sl"] - t["entry"]) * d / t["risk"], 3))
            break
        t["ext"] = max(t["ext"], H[j]) if d == 1 else min(t["ext"], L[j])
        t["mfe_R"] = round(max(t.get("mfe_R", 0), (t["ext"] - t["entry"]) * d / t["risk"]), 2)
        if not t["be"] and (t["ext"] - t["entry"]) * d >= t["risk"]:
            t["sl"], t["be"] = t["entry"], True
        if t["be"] and not math.isnan(a[j]):
            trail = t["ext"] - d * cfg.trail_atr * a[j]
            t["sl"] = max(t["sl"], trail) if d == 1 else min(t["sl"], trail)
        t["last_bar"] = idx[j]
        if t["bars"] >= cfg.horizon:
            t.update(status="CLOSED", exit=float(C[j]), exit_time=idx[j], R=round((C[j] - t["entry"]) * d / t["risk"], 3))
            break
    if t["status"] == "CLOSED":
        t["last_bar"] = t["exit_time"]
        return (f"ปิด Paper {t['side']} {t['tf']} ({t['mode']}) @ {t['exit']:,.0f} → {t['R']:+.2f}R "
                f"(กำไรสูงสุดระหว่างทาง {t.get('mfe_R', 0):+.1f}R)")
    return None


def write_csv(st: dict[str, Any]) -> None:
    rows = st.get("trades", [])
    if rows:
        pd.DataFrame(rows).to_csv(TRADES_CSV, index=False, encoding="utf-8-sig")


def stats(trades: list[dict[str, Any]]) -> str:
    closed = [t for t in trades if t["status"] == "CLOSED"]
    if not closed:
        return f"ยังไม่มี Paper trade ที่ปิด (เปิดอยู่ {sum(t['status'] == 'OPEN' for t in trades)})"
    def line(label: str, group: list[dict[str, Any]]) -> str:
        if not group:
            return f"{label}: ยังไม่มีไม้ที่ปิด"
        rs = np.array([t["R"] for t in group])
        pf = rs[rs > 0].sum() / -rs[rs < 0].sum() if (rs < 0).any() else float("inf")
        return (f"{label}: {len(rs)} ไม้ · ชนะ {np.mean(rs > 0) * 100:.0f}% · รวม {rs.sum():+.2f}R · "
                f"เฉลี่ย {rs.mean():+.2f}R · PF {pf:.2f}")
    lines = [line("✅ ตามเทรนด์ Weekly (ที่แจ้งเตือน)", [t for t in closed if t.get("aligned", True)]),
             line("🚫 สวนเทรนด์ (กรองทิ้ง ไม่แจ้ง)", [t for t in closed if not t.get("aligned", True)])]
    for key in sorted({(t["tf"], t["mode"]) for t in closed}):
        sub = np.array([t["R"] for t in closed if (t["tf"], t["mode"]) == key])
        lines.append(f"  {key[0]} {key[1]}: {len(sub)} ไม้, รวม {sub.sum():+.2f}R")
    lines.append(f"เปิดอยู่ {sum(t['status'] == 'OPEN' for t in trades)} ไม้")
    return "\n".join(lines)


# ───────────────────────── main scan ─────────────────────────
def run_once() -> None:
    env = load_env()
    st = load_state()
    now = datetime.now(timezone.utc)
    first_run = not st
    if first_run:
        st = {"started_at": now.isoformat(), "seen": [], "trades": [], "last_weekly": "", "final_sent": False}
    seen = set(st["seen"])
    started = datetime.fromisoformat(st["started_at"])
    new_alerts = 0

    weekly_df: Optional[pd.DataFrame] = None
    try:                                         # weekly first: its structure filters the 4H/1D signals
        weekly_df = klines("1w", limit=1000)
    except Exception as e:
        log.error("klines 1w failed: %s", e)
    bias, wstate = weekly_bias(weekly_df)
    prev = st.get("weekly_bias", {}).get("state")
    st["weekly_bias"] = {"bias": bias, "state": wstate}
    if prev and prev != wstate:
        jlog(st, "trend", f"Weekly {prev} -> {wstate} ({BIAS_TH[bias]})")
    st["scans"] = st.get("scans", 0) + 1
    for tf, (market, cfg) in TF.items():
        if tf == "1w":
            if weekly_df is None:
                continue
            df = weekly_df
        else:
            try:
                df = klines(tf, limit=1500 if market == "futures" else 1000)
            except Exception as e:
                log.error("klines %s failed: %s", tf, e)
                continue
        # 1) manage open paper trades on this timeframe
        for t in st["trades"]:
            if t["status"] == "OPEN" and t["tf"] == tf:
                msg = update_trade(t, df, cfg)
                if msg:
                    jlog(st, "close", f"#{t['id']} {t['tf']} {t['side']} {t['R']:+.2f}R" + ("" if t.get("aligned", True) else " (filtered)"))
                if msg and t.get("aligned", True):
                    notify(env, f"BTC paper trade closed ({tf})", msg, tags="checkered_flag")
        # 2) new signals
        for s in find_signals(SYMBOL, "btc", df, cfg):
            key = sig_key(tf, s)
            if key in seen:
                continue
            seen.add(key)
            entry_dt = pd.Timestamp(s.entry_time, tz="UTC")
            if first_run or entry_dt.to_pydatetime() + timedelta(hours=TF_HOURS[tf]) < started:
                continue                     # history before the watcher started: record, don't alert
            side = "LONG" if s.side == "BULL" else "SHORT"
            risk = abs(s.entry - s.stop)
            trade = {"id": len(st["trades"]) + 1, "tf": tf, "side": side, "mode": s.mode, "p1": s.p1, "p2": s.p2,
                     "entry_time": s.entry_time, "entry": s.entry, "sl0": s.stop, "sl": s.stop, "risk": risk,
                     "ext": s.entry, "be": False, "bars": 0, "last_bar": s.entry_time, "status": "OPEN",
                     "rsi1": s.rsi1, "rsi2": s.rsi2, "alerted_at": now.isoformat(),
                     "aligned": is_aligned(tf, side, bias), "weekly_state": wstate}
            update_trade(trade, df, cfg)     # catch up if the PC was asleep since the signal bar
            st["trades"].append(trade)
            if not trade["aligned"]:         # counter-trend: track silently, no alert
                log.info("filtered %s %s %s (weekly %s)", tf, side, s.mode, wstate)
                jlog(st, "filter", f"#{trade['id']} {tf} {side} {s.mode} @ {s.entry:,.0f} blocked: weekly {wstate}")
                continue
            new_alerts += 1
            jlog(st, "enter", f"#{trade['id']} {tf} {side} {s.mode} @ {s.entry:,.0f} SL {s.stop:,.0f} · RSI {s.rsi1}->{s.rsi2}")
            emoji = "🟢" if side == "LONG" else "🔴"
            body = (f"{emoji} {side} BTCUSDT Futures · TF {tf.upper()} · {TH_MODE[s.mode]}\n"
                    f"{'Bullish' if side == 'LONG' else 'Bearish'} divergence: RSI {s.rsi1} → {s.rsi2}\n"
                    f"Entry ≈ {s.entry:,.0f} (ปิดแท่ง {s.entry_time} UTC)\n"
                    f"SL {s.stop:,.0f} ({risk / s.entry * 100:.1f}%) · เป้าอ้างอิง 2R {s.entry + (2 if side == 'LONG' else -2) * risk:,.0f}\n"
                    f"บริหาร: ถึง +1R เลื่อน SL ไปทุน แล้ว trailing 3×ATR\n"
                    f"เทรนด์ Weekly: {BIAS_TH[bias]} ({wstate}) ✅ ไม้นี้ไปทางเดียวกับเทรนด์ใหญ่\n"
                    f"{size_hint(env, s.entry, s.stop)}\n"
                    f"บันทึกเป็น Paper trade #{trade['id']} แล้ว · ไม่ใช่คำแนะนำการลงทุน")
            notify(env, f"BTC {side} signal {tf.upper()} ({s.mode})", body, priority="high",
                   tags="green_circle" if side == "LONG" else "red_circle")

    st["seen"] = sorted(seen)
    # 3) weekly summary (Monday, once)
    week = now.strftime("%G-W%V")
    if st.get("last_weekly") != week:            # first run of each ISO week (weekly candle closes Mon 00:00 UTC)
        if weekly_df is not None:
            send_weekly_analysis(env, weekly_df)
            jlog(st, "weekly", f"weekly report sent · {wstate}")
        if not first_run:
            day = (now - started).days
            notify(env, "BTC divergence study - weekly", f"สัปดาห์ที่ {day // 7 + 1} (วันที่ {day}/{STUDY_DAYS})\n{stats(st['trades'])}",
                   tags="calendar")
        st["last_weekly"] = week
    # 4) final 90-day report
    if not st.get("final_sent") and now - started >= timedelta(days=STUDY_DAYS):
        report = (f"สรุปผลวิจัย 3 เดือน BTC Divergence ({started:%Y-%m-%d} → {now:%Y-%m-%d})\n{stats(st['trades'])}\n\n"
                  "เกณฑ์ที่ตั้งไว้ล่วงหน้า (วัดกลุ่มตามเทรนด์ Weekly): ผ่านเมื่อ ≥ 10 ไม้ที่ปิดแล้ว และ PF > 1.3 และรวม R > 0\n"
                  "ส่งไฟล์ data/btc_watch_trades.csv ให้ Claude วิเคราะห์ต่อ")
        (DATA / "btc_study_report.txt").write_text(report, encoding="utf-8")
        notify(env, "BTC divergence study - 90-day result", report, priority="high", tags="trophy")
        st["final_sent"] = True
    if first_run:
        notify(env, "BTC divergence watch started",
               f"เริ่มเฝ้า BTCUSDT (4H / 1D / 1W) แล้ว · วิจัย {STUDY_DAYS} วันถึง {(now + timedelta(days=STUDY_DAYS)):%d %b %Y}\n"
               f"ระบบจะแจ้งเมื่อเกิด Divergence ใหม่ และสรุปทุกวันจันทร์", tags="rocket")
    try:
        cutter_alerts(env, st, now)
    except Exception as e:
        log.error("cutter check failed: %s", e)
    st["last_run"] = now.isoformat()
    save_state(st)
    write_csv(st)
    log.info("run ok: %d new alerts, %d trades", new_alerts, len(st["trades"]))


def cutter_alerts(env: dict[str, str], st: dict[str, Any], now: datetime) -> None:
    """Hourly: Cutter checklist on CLOSED weeks + live price vs the Fibo 78.6% zone (35-41k).
    Pushes: zone entry (at most every 14 days) · zone + weekly bullish div (once a week, high) · 4/4 (once a week, high)."""
    from .cutter import evaluate, lines
    from .div_now import live
    wv = live(SYMBOL, "1w", 1000)
    price = float(wv["close"].iloc[-1])
    ev = evaluate(wv, price, closed_only=True)
    lv = evaluate(wv, price, closed_only=False)          # the live week can break a divergence before it closes
    div_valid = ev["div_ok"] and lv["div_ok"]
    week = now.strftime("%G-W%V")
    st["cutter"] = {"at": now.isoformat()[:16], "passed_closed": ev["passed"], "passed_live": lv["passed"],
                    "div_valid": div_valid, "in_zone": ev["in_zone"], "price": price,
                    "items_live": {i["key"]: i["ok"] for i in lv["items"]}}
    body = "\n".join(lines(lv)) + "\nยืนยันจริงเมื่อแท่ง Weekly ปิด (จันทร์ 07:00) · ไม่ใช่คำแนะนำการลงทุน"
    if ev["in_zone"] and div_valid and st.get("cutter_conf_week") != week:
        notify(env, "BTC CONFLUENCE: Fibo 78.6% + weekly bullish div", "⭐ " + body, priority="urgent", tags="star")
        st["cutter_conf_week"] = week
        jlog(st, "enter", f"Cutter confluence: price {price:,.0f} in 78.6% zone + weekly bullish div ({ev['passed']}/4)")
    elif ev["in_zone"] and now.isoformat() > st.get("cutter_zone_next", ""):
        notify(env, "BTC reached the Fibo 78.6% zone", "📍 " + body, priority="high", tags="round_pushpin")
        st["cutter_zone_next"] = (now + timedelta(days=14)).isoformat()
        jlog(st, "trend", f"price {price:,.0f} entered 78.6% zone · checklist {ev['passed']}/4")
    if ev["passed"] == 4 and div_valid and st.get("cutter_4_week") != week:
        notify(env, "BTC Cutter checklist 4/4", "✅ " + body, priority="urgent", tags="white_check_mark")
        st["cutter_4_week"] = week
        jlog(st, "enter", f"Cutter checklist 4/4 at {price:,.0f}")


def send_weekly_analysis(env: dict[str, str], weekly_df: Optional[pd.DataFrame] = None) -> str:
    """Cutter-style structure analysis of the last CLOSED weekly candle, pushed to the phone."""
    from .btc_report import analyse, format_report, upcoming_events
    df = weekly_df if weekly_df is not None else klines("1w", limit=1000)
    x = analyse(df[["open", "high", "low", "close"]], capital=float(env.get("BTC_CAPITAL_USDT", 1000)),
                risk_pct=float(env.get("BTC_RISK_PCT", 1.0)))
    title, body = format_report(x, upcoming_events())
    try:                                        # Cutter checklist on the weeks that have CLOSED
        from .cutter import evaluate, lines
        from .div_now import live
        wv = live(SYMBOL, "1w", 1000)
        ev = evaluate(wv, float(wv["close"].iloc[-1]), closed_only=True)
        body += "\n\n" + "\n".join(lines(ev))
        title += f" - Cutter {ev['passed']}/4"
    except Exception as e:
        log.error("cutter checklist failed: %s", e)
    (DATA / "btc_weekly_analysis.txt").write_text(body, encoding="utf-8")
    try:                                        # chart first, so the text lands on top in the phone feed
        from .btc_chart import render
        png = render(df, x, DATA / f"btc_weekly_{x['date']}.png")
        L = x["long"]
        cap = (f"LONG {L['entry_lo']:,.0f}-{L['entry_hi']:,.0f} SL {L['sl']:,.0f} TP "
               + " / ".join(f"{p:,.0f}" for p, _ in L["tps"]) + f" | SHORT < {x['short']['entry_hi']:,.0f}")
        notify_image(env, png, f"BTC 1W chart {x['date']}", cap)
    except Exception as e:
        log.error("chart failed: %s", e)
    notify(env, title, body, priority="high", tags="bar_chart")
    return body


def init() -> None:
    env = load_env()
    if not env.get("NTFY_TOPIC"):
        topic = "btc-div-" + secrets.token_hex(8)
        with ENV_FILE.open("a", encoding="utf-8") as fh:
            fh.write(f"\n# BTC divergence watcher\nNTFY_TOPIC={topic}\nBTC_CAPITAL_USDT=1000\nBTC_RISK_PCT=1\nBTC_MAX_LEVERAGE=3\n")
        env["NTFY_TOPIC"] = topic
    print("=" * 60)
    print(" Your private alert channel (ntfy topic):")
    print(f"    {env['NTFY_TOPIC']}")
    print("=" * 60)
    print(" On your iPhone:")
    print("   1. Install 'ntfy' from the App Store (free)")
    print("   2. Tap  +  -> enter the topic above exactly -> Subscribe")
    print("   3. Allow notifications")
    print(" Capital / risk per trade are in .env (BTC_CAPITAL_USDT, BTC_RISK_PCT).")
    ok = notify(env, "Test from BTC divergence watch", "ถ้าเห็นข้อความนี้ แปลว่าแจ้งเตือนใช้งานได้แล้ว ✅", tags="white_check_mark")
    print("\n Test notification sent." if ok else "\n Could not send test notification - check internet.")


def status() -> None:
    st = load_state()
    if not st:
        print("Watcher has not run yet.")
        return
    started = datetime.fromisoformat(st["started_at"])
    print(f"Started {started:%Y-%m-%d %H:%M} UTC · day {(datetime.now(timezone.utc) - started).days}/{STUDY_DAYS} · last run {st.get('last_run', '-')}")
    print(stats(st["trades"]))
    for t in st["trades"]:
        if t["status"] == "OPEN":
            print(f"  OPEN #{t['id']} {t['side']} {t['tf']} {t['mode']} entry {t['entry']:,.0f} SL {t['sl']:,.0f} bars {t['bars']}")


def backtest() -> None:
    starts = {"4h": int(pd.Timestamp("2019-09-08", tz="UTC").timestamp() * 1000),
              "1d": int(pd.Timestamp("2019-09-08", tz="UTC").timestamp() * 1000),
              "1w": int(pd.Timestamp("2017-08-14", tz="UTC").timestamp() * 1000)}
    for tf, (_, cfg) in TF.items():
        df = klines(tf, start_ms=starts[tf])
        sigs = find_signals(SYMBOL, "btc", df, cfg)
        base = random_baseline(SYMBOL, "btc", df, sigs, per_signal=10, cfg=cfg)
        print(f"\n### BTCUSDT {tf.upper()}  {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}  ({len(df)} bars, horizon {cfg.horizon} bars)")
        print_table(f"BTC {tf}", sigs + base)
        last = [s for s in sigs if s.mode != "RANDOM"][-6:]
        for s in last:
            print(f"   recent: {s.side} {s.mode:<9} entry {s.entry_time} @ {s.entry:,.0f}  R={s.R_runner}")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--once", action="store_true")
    g.add_argument("--init", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--backtest", action="store_true")
    g.add_argument("--analysis", action="store_true", help="send the weekly structure analysis now")
    a = ap.parse_args(argv)
    try:
        if a.once:
            run_once()
        elif a.init:
            init()
        elif a.status:
            status()
        elif a.analysis:
            print(send_weekly_analysis(load_env()))
        else:
            backtest()
    except Exception:
        log.error("fatal: %s", traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
