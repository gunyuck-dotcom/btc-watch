"""Weekly RSI-divergence study — checks claims like "TFW divergence succeeds 85%++".

    python -m app.weekly_div                 # traditional assets (Yahoo) + every Binance USDT coin
    python -m app.weekly_div --no-crypto     # only oil / gold / indices

Rules (written from the Cutter Trade posts, fixed before looking at results)
  Bearish: two weekly swing highs 4–52 weeks apart, price makes a HIGHER high, RSI(14) makes a LOWER high,
           first RSI peak ≥ 70.   Bullish: mirror (lower low, higher RSI low, first RSI trough ≤ 30).
  A swing point counts only after 2 more weekly bars on each side have closed (no look-ahead).
  Three entry modes:
    immediate  – enter as soon as the 2nd swing is confirmed            (the page says: don't do this)
    break      – enter when a weekly bar CLOSES through the neckline    ("หลุดโครงสร้าง")
                 (bear: lowest low between the peaks; bull: highest high between the troughs)
    third      – enter when a 3rd swing forms that is still divergent vs the 1st ("เขาลูกที่สาม")
  Stop = the pattern's extreme + 0.5 weekly ATR. Followed for up to 52 weeks.

Outcome metrics per signal
  hit_2R      reached 2× the stop distance in the signal direction BEFORE the stop  (≈ "success")
  move20      moved ≥ 20% in the signal direction before the stop
  ret_26w / ret_52w   % move in the signal direction after 26 / 52 weeks (no stop)
  R_runner    R-multiple of a managed trade: breakeven at +1R, then 3×ATR trailing stop, max 52 weeks
Survivorship: crypto uses coins listed TODAY; delisted coins are missing, which flatters bullish results.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp
import numpy as np
import pandas as pd

from .indicators import atr, rsi

K = 2
GAP_MIN, GAP_MAX = 4, 52
CONFIRM_MAX = 26
HORIZON = 52


@dataclass(frozen=True)
class DivConfig:
    """Bar-count parameters, so the same detector works on 1W, 1D or 4h bars."""
    k: int = K
    gap_min: int = GAP_MIN
    gap_max: int = GAP_MAX
    confirm_max: int = CONFIRM_MAX
    horizon: int = HORIZON
    rsi_hi: float = 70.0
    rsi_lo: float = 30.0
    stop_atr: float = 0.5
    trail_atr: float = 3.0


WEEKLY = DivConfig()
YAHOO = {
    "BZ=F": "Brent oil", "CL=F": "WTI oil", "GC=F": "Gold", "SI=F": "Silver", "HG=F": "Copper",
    "^GSPC": "S&P 500", "^NDX": "Nasdaq 100", "^DJI": "Dow Jones", "^N225": "Nikkei 225",
    "^SET.BK": "SET Index", "EURUSD=X": "EUR/USD", "BTC-USD": "Bitcoin (2014+)",
}
STABLE = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "EUR", "AEUR", "XUSD", "USD1", "PAXG", "WBTC", "WBETH", "BFUSD"}


@dataclass
class DivSignal:
    asset: str
    group: str
    side: str            # BEAR | BULL
    mode: str            # immediate | break | third
    p1: str
    p2: str
    entry_time: str
    entry: float
    stop: float
    rsi1: float
    rsi2: float
    hit_2R: Optional[bool] = None
    move20: Optional[bool] = None
    ret_26w: Optional[float] = None
    ret_52w: Optional[float] = None
    R_runner: Optional[float] = None


def pivots(v: np.ndarray, kind: str, k: int = K) -> list[int]:
    out = []
    for i in range(k, len(v) - k):
        seg = v[i - k: i + k + 1]
        if np.isnan(seg).any():
            continue
        if (kind == "high" and v[i] == seg.max() and v[i] > v[i - 1]) or (kind == "low" and v[i] == seg.min() and v[i] < v[i - 1]):
            out.append(i)
    return out


def _outcome(df: pd.DataFrame, a: np.ndarray, e: int, entry: float, stop: float, d: int,
             cfg: DivConfig = WEEKLY) -> dict[str, Any]:
    """d = +1 bullish / −1 bearish. Walks forward from bar e+1."""
    H, L, C = df["high"].values, df["low"].values, df["close"].values
    risk = (entry - stop) * d
    res: dict[str, Any] = {"hit_2R": None, "move20": None, "ret_26w": None, "ret_52w": None, "R_runner": None}
    if risk <= 0:
        return res
    end = min(len(df) - 1, e + cfg.horizon)
    if end <= e:
        return res
    tgt2, tgt20 = entry + d * 2 * risk, entry * (1 + d * 0.20)
    hit2 = m20 = None
    for j in range(e + 1, end + 1):
        stop_hit = (L[j] <= stop) if d == 1 else (H[j] >= stop)
        if hit2 is None:
            if stop_hit:
                hit2 = False
            elif (H[j] >= tgt2) if d == 1 else (L[j] <= tgt2):
                hit2 = True
        if m20 is None:
            if stop_hit:
                m20 = False
            elif (H[j] >= tgt20) if d == 1 else (L[j] <= tgt20):
                m20 = True
        if hit2 is not None and m20 is not None:
            break
    full = e + cfg.horizon <= len(df) - 1           # only judge "not reached" when the full horizon has elapsed
    res["hit_2R"] = hit2 if hit2 is not None else (False if full else None)
    res["move20"] = m20 if m20 is not None else (False if full else None)
    if e + 26 < len(df):
        res["ret_26w"] = round((C[e + 26] / entry - 1) * 100 * d, 2)
    if e + 52 < len(df):
        res["ret_52w"] = round((C[e + 52] / entry - 1) * 100 * d, 2)
    # managed runner: BE at +1R, then 3×ATR chandelier, max 52 weeks
    sl, ext, be = stop, entry, False
    for j in range(e + 1, end + 1):
        if (L[j] <= sl) if d == 1 else (H[j] >= sl):
            res["R_runner"] = round((sl - entry) * d / risk, 3)
            return res
        ext = max(ext, H[j]) if d == 1 else min(ext, L[j])
        if not be and (ext - entry) * d >= risk:
            sl, be = entry, True
        if be and not np.isnan(a[j]):
            tr = ext - d * cfg.trail_atr * a[j]
            sl = max(sl, tr) if d == 1 else min(sl, tr)
    if full:
        res["R_runner"] = round((C[end] - entry) * d / risk, 3)
    return res


def find_signals(asset: str, group: str, df: pd.DataFrame, cfg: DivConfig = WEEKLY) -> list[DivSignal]:
    if len(df) < 60:
        return []
    H, L, C = df["high"].values, df["low"].values, df["close"].values
    r = rsi(df["close"]).values
    a = atr(df).values
    t = [x.strftime("%Y-%m-%d %H:%M") for x in df.index]
    out: list[DivSignal] = []
    for side in ("BEAR", "BULL"):
        d = -1 if side == "BEAR" else 1
        piv = pivots(H if side == "BEAR" else L, "high" if side == "BEAR" else "low", cfg.k)
        piv = [p for p in piv if p >= 20]      # RSI warm-up
        for n in range(1, len(piv)):
            p1, p2 = piv[n - 1], piv[n]
            if not cfg.gap_min <= p2 - p1 <= cfg.gap_max:
                continue
            if side == "BEAR":
                ok = H[p2] > H[p1] and r[p2] < r[p1] - 2 and r[p1] >= cfg.rsi_hi
                neck = float(L[p1:p2 + 1].min())
                ext = float(H[p2])
            else:
                ok = L[p2] < L[p1] and r[p2] > r[p1] + 2 and r[p1] <= cfg.rsi_lo
                neck = float(H[p1:p2 + 1].max())
                ext = float(L[p2])
            if not ok:
                continue

            def add(mode: str, e: int, extreme: float) -> None:
                if e >= len(df) or np.isnan(a[e]):
                    return
                stop = extreme - d * cfg.stop_atr * a[e]
                s = DivSignal(asset, group, side, mode, t[p1], t[p2], t[e], float(C[e]), float(stop),
                              round(float(r[p1]), 1), round(float(r[p2]), 1))
                for k2, v2 in _outcome(df, a, e, float(C[e]), float(stop), d, cfg).items():
                    setattr(s, k2, v2)
                out.append(s)

            conf = p2 + cfg.k
            add("immediate", conf, ext)
            # break of neckline — cancelled if the 2nd extreme is exceeded first
            for j in range(conf, min(len(df), p2 + cfg.confirm_max + 1)):
                if (H[j] > ext) if side == "BEAR" else (L[j] < ext):
                    break
                if (C[j] < neck) if side == "BEAR" else (C[j] > neck):
                    add("break", j, ext)
                    break
            # third swing still divergent vs the first
            if n + 1 < len(piv):
                p3 = piv[n + 1]
                if p3 - p2 <= cfg.confirm_max:
                    if side == "BEAR" and r[p3] < r[p1] - 2:
                        add("third", p3 + cfg.k, float(max(H[p2], H[p3])))
                    if side == "BULL" and r[p3] > r[p1] + 2:
                        add("third", p3 + cfg.k, float(min(L[p2], L[p3])))
    return out


def random_baseline(asset: str, group: str, df: pd.DataFrame, sigs: list[DivSignal], per_signal: int = 5,
                    seed: int = 7, cfg: DivConfig = WEEKLY) -> list[DivSignal]:
    """Same asset, same direction, same stop distance (%) — but entered on RANDOM weeks.
    If divergence has real value, it must beat this baseline, not just look good on its own."""
    rng = np.random.default_rng(seed)
    a = atr(df).values
    C = df["close"].values
    t = [x.strftime("%Y-%m-%d %H:%M") for x in df.index]
    out = []
    for s in sigs:
        d = 1 if s.side == "BULL" else -1
        stop_pct = abs(s.entry - s.stop) / s.entry
        for _ in range(per_signal):
            e = int(rng.integers(20, len(df) - 1))
            entry = float(C[e])
            stop = entry * (1 - d * stop_pct)
            r = DivSignal(asset, group, s.side, "RANDOM", "", "", t[e], entry, stop, 0.0, 0.0)
            for k2, v2 in _outcome(df, a, e, entry, stop, d, cfg).items():
                setattr(r, k2, v2)
            out.append(r)
    return out


# ───────────────────────── data ─────────────────────────
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}


def _finish_weekly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) and (pd.Timestamp.now(tz="UTC") - df.index[-1]).days < 7:
        df = df.iloc[:-1]                       # drop the still-forming week
    return df


async def yahoo_weekly(session: aiohttp.ClientSession, sym: str) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
    last: Exception | str = "rate limited"
    for attempt in range(3):
        try:
            # range=max silently returns MONTHLY bars → ask for explicit dates to get true weekly bars
            params = {"period1": "631152000", "period2": str(int(time.time())), "interval": "1wk",
                      "includeAdjustedClose": "false", "events": ""}
            async with session.get(url, params=params, headers=UA) as resp:
                if resp.status == 429:
                    await asyncio.sleep(3 * (attempt + 1))
                    continue
                resp.raise_for_status()
                js = await resp.json()
            res = js["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            idx = pd.to_datetime(res["timestamp"], unit="s", utc=True)
            df = _finish_weekly(pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"],
                                              "close": q["close"]}, index=idx).astype(float))
            if len(df) < 60:
                raise RuntimeError(f"only {len(df)} bars returned")
            span_w = (df.index[-1] - df.index[0]).days / 7
            if len(df) < span_w * 0.8:               # guard: not really weekly
                raise RuntimeError(f"data is not weekly ({len(df)} bars over {span_w:.0f} weeks)")
            return df
        except (aiohttp.ClientError, KeyError, TypeError, IndexError, RuntimeError) as e:
            last = e
            await asyncio.sleep(2)
    raise RuntimeError(f"Yahoo {sym}: {last}")


async def binance_weekly_all(session: aiohttp.ClientSession, min_weeks: int = 104) -> dict[str, pd.DataFrame]:
    base = "https://api.binance.com"
    async with session.get(f"{base}/api/v3/exchangeInfo", params={"permissions": "SPOT"}) as r:
        info = await r.json()
    syms = [s["symbol"] for s in info["symbols"] if s["status"] == "TRADING" and s["quoteAsset"] == "USDT"
            and s["baseAsset"] not in STABLE and not any(s["baseAsset"].endswith(x) for x in ("UP", "DOWN", "BULL", "BEAR"))]
    sem = asyncio.Semaphore(5)
    out: dict[str, pd.DataFrame] = {}

    async def one(sym: str) -> None:
        async with sem:
            try:
                async with session.get(f"{base}/api/v3/klines", params={"symbol": sym, "interval": "1w", "limit": 1000}) as r:
                    rows = await r.json()
            except Exception:
                return
        if not isinstance(rows, list) or len(rows) < min_weeks:
            return
        idx = pd.to_datetime([x[0] for x in rows], unit="ms", utc=True)
        df = pd.DataFrame({"open": [float(x[1]) for x in rows], "high": [float(x[2]) for x in rows],
                           "low": [float(x[3]) for x in rows], "close": [float(x[4]) for x in rows]}, index=idx)
        out[sym] = _finish_weekly(df)
    await asyncio.gather(*(one(s) for s in syms))
    return out


# ───────────────────────── report ─────────────────────────
def summarize(sigs: list[DivSignal]) -> dict[str, Any]:
    def pct(xs: list[Optional[bool]]) -> Optional[float]:
        xs2 = [x for x in xs if x is not None]
        return round(100 * sum(xs2) / len(xs2), 1) if xs2 else None

    def med(xs: list[Optional[float]]) -> Optional[float]:
        xs2 = [x for x in xs if x is not None and math.isfinite(x)]
        return round(float(np.median(xs2)), 1) if xs2 else None

    rr = [s.R_runner for s in sigs if s.R_runner is not None]
    return {"n": len(sigs), "hit_2R_%": pct([s.hit_2R for s in sigs]), "move20_%": pct([s.move20 for s in sigs]),
            "med_ret_26w_%": med([s.ret_26w for s in sigs]), "med_ret_52w_%": med([s.ret_52w for s in sigs]),
            "avg_R_runner": round(float(np.mean(rr)), 2) if rr else None,
            "PF_runner": round(sum(x for x in rr if x > 0) / -sum(x for x in rr if x < 0), 2) if any(x < 0 for x in rr) else None}


def print_table(title: str, sigs: list[DivSignal]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'side':<5} {'mode':<10} {'n':>4} {'2R<SL':>8} {'move20%':>8} {'med 26w':>8} {'med 52w':>8} {'avgR':>6} {'PF':>5}")
    for side in ("BEAR", "BULL"):
        for mode in ("immediate", "break", "third", "RANDOM"):
            s = summarize([x for x in sigs if x.side == side and x.mode == mode])
            if not s["n"]:
                continue
            f = lambda v, suf="": "–" if v is None else f"{v}{suf}"
            print(f"{side:<5} {mode:<10} {s['n']:>4} {f(s['hit_2R_%'], '%'):>8} {f(s['move20_%'], '%'):>8} "
                  f"{f(s['med_ret_26w_%'], '%'):>8} {f(s['med_ret_52w_%'], '%'):>8} {f(s['avg_R_runner']):>6} {f(s['PF_runner']):>5}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-crypto", action="store_true")
    ap.add_argument("--out", default="weekly_divergence_signals.csv")
    a = ap.parse_args()
    all_sigs: list[DivSignal] = []
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        print("Downloading oil / gold / indices (weekly) from Yahoo Finance ...", flush=True)
        trad: list[DivSignal] = []
        for sym, name in YAHOO.items():
            try:
                df = await yahoo_weekly(session, sym)
                s = find_signals(f"{name} ({sym})", "traditional", df)
                trad += s + random_baseline(f"{name} ({sym})", "traditional", df,
                                            [x for x in s if x.mode == "break"])
                print(f"  {name:<16} {len(df):>5} weeks ({df.index[0]:%Y}-{df.index[-1]:%Y}) -> {len(s)} signals", flush=True)
            except Exception as e:
                print(f"  {name:<16} FAILED: {e}", flush=True)
            await asyncio.sleep(0.5)
        all_sigs += trad
        crypto: list[DivSignal] = []
        if not a.no_crypto:
            print("\nDownloading every Binance USDT coin (weekly, >= 2 years history) ...", flush=True)
            data = await binance_weekly_all(session)
            for sym, df in data.items():
                fs = find_signals(sym, "crypto", df)
                crypto += fs + random_baseline(sym, "crypto", df, [x for x in fs if x.mode == "break"])
            print(f"  {len(data)} coins -> {sum(1 for x in crypto if x.mode != 'RANDOM')} signals", flush=True)
            all_sigs += crypto

    print_table("OIL / METALS / INDICES / FX (all)", trad)
    oil = [s for s in trad if "=F)" in s.asset and ("BZ" in s.asset or "CL" in s.asset)]
    print_table("OIL ONLY (Brent + WTI)", oil)
    print("\n  Every bearish oil signal (check these dates on TradingView):")
    for s in oil:
        if s.side == "BEAR" and s.mode != "RANDOM":
            print(f"   {s.asset:<22} {s.mode:<9} entry {s.entry_time} @ {s.entry:.2f}  RSI {s.rsi1}→{s.rsi2}  "
                  f"2R:{s.hit_2R}  52w:{s.ret_52w}%")
    if crypto:
        print_table("ALL BINANCE COINS", crypto)
    print("\n2R<SL = reached 2x stop distance before stop | move20% = moved 20% before stop"
          "\nmed 26w/52w = median % move in signal direction (no stop) | avgR/PF = managed trade with SL + trailing"
          "\nRANDOM = random weeks, same direction & stop size. Divergence must beat RANDOM to be worth anything.")
    for grp, sg in (("ALL BINANCE COINS", crypto),):
        if not sg:
            continue
        print(f"\n=== {grp}: BULL signals by year (clustering check) ===")
        df_ = pd.DataFrame([dataclasses.asdict(x) for x in sg if x.side == "BULL" and x.mode != "RANDOM"])
        if len(df_):
            df_["year"] = df_["entry_time"].str[:4]
            g = df_.groupby(["year", "mode"]).agg(n=("asset", "size"), avgR=("R_runner", "mean")).round(2)
            print(g.unstack("mode").astype(object).fillna("-").to_string())
    with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=[f.name for f in dataclasses.fields(DivSignal)])
        w.writeheader()
        for s in all_sigs:
            w.writerow(dataclasses.asdict(s))
    print(f"\nAll signals -> {a.out}")


if __name__ == "__main__":
    asyncio.run(main())
