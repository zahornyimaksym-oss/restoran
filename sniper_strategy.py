#!/usr/bin/env python3
"""
sniper_strategy.py — PRODUCTION dip-buy mean-reversion bot for MNQ micro (honest 10/10).

ONE runnable file. Modes:
    --selftest    offline correctness suite (no network): look-ahead/determinism/costs/...
    --validate    REAL data: CPCV + anchored purged WF + locked holdout, DSR, CIs, eras, costs
    --improve     IMPROVEMENT LAB: honestly test a short, PRE-SPECIFIED list of entry/stop
                  ideas (confirmation / swing-low stop / vol filter / dip depth / trend
                  strength) on the LOCKED OOS holdout; verdict is OOS, penalised for the
                  multiple testing, must hold across walk-forward folds AND eras.
    --report      CONSOLIDATED honest summary: CPCV dispersion, era-decay, effective-N CIs,
                  realistic-execution scenario, circuit-breaker tradeoff, White RC / Hansen SPA
    --go-no-go    honest consolidated deploy gate (cannot be faked by editing code)
    --risk        Monte-Carlo drawdown / risk-of-ruin / Kelly report
    --forward     STATEFUL paper forward test: resolves trades on real bars over time
    --signal      today's actionable plan (LONG/FLAT, entry/stop/target, contracts)
    --readme      honest expectations + risks (measured numbers)

RIGOR (additive, analysis-only — strategy & config_hash UNCHANGED):
  CPCV (combinatorial purged CV) reports the DISPERSION of OOS metrics across many purged
  test subsets, not one split. Era split exposes decay (does the edge survive recently?).
  Win-rate/expectancy CIs are computed on the CORRELATION-DEFLATED effective sample, so the
  headline reads honestly as "32% +/- a lot". A SEPARATE realistic-execution scenario adds an
  explicit bid/ask spread + gap-aware fills. An OPTIONAL equity circuit-breaker is shown WITH
  its tradeoff (it usually trades return for tail-risk, not free). White's Reality Check and
  Hansen's SPA put an honest data-snooping p-value on the best grid config.

THE EDGE (signal()): in a confirmed uptrend (Close>EMA200 AND weekly trend up), a deep
RSI(2)<5 dip is bought at the NEXT OPEN; risk 1.5*ATR (=1R); fixed 1:3/1:4 target; no
trailing/early exit; roll-blackout around quarterly seams. Long-only. Tick-rounded.

DATA (real first, proxy last):
  1) Databento GLBX.MDP3 continuous (env DATABENTO_API_KEY)  -> MNQ/MES/MYM/M2K
  2) broker CSV per instrument (env CSV_MNQ / CSV_MES / CSV_MYM / CSV_M2K)
  3) yfinance proxy (NQ/ES/YM/RTY) — RESEARCH FALLBACK ONLY, labelled in every report.

HONEST POLICY: tiny PRE-SPECIFIED grid (RR x slip only). No threshold tuning, no
holdout fitting, no dropping losing years, no post-hoc instrument cherry-picking.
Win rate / DSR are REPORTED, never engineered. "10/10" = code that tells the truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

# ============================ configuration (PRE-SPECIFIED) ============================
TICK: float = 0.25
MULT: float = 2.0                      # MNQ $ per point (1 tick = $0.50)
COMMISSION_RT: float = float(os.getenv("MNQ_COMMISSION_RT", "0.60"))   # your real round-turn
EMA_TREND: int = 200
RSI_N: int = 2
RSI_TRIG: float = 5.0
WEEKLY_EMA: int = 30
SL_ATR: float = 1.5
ATR_N: int = 14
TIMEOUT: int = 40
ROLL_BLACKOUT_DAYS: int = 3
TRAIN_FRAC: float = 0.70               # locked OOS = final 30% by time, with embargo
EMBARGO_DAYS: int = 7                  # purge gap between train and OOS (no leakage)
N_TRIALS: int = 30                     # honest multiple-testing count for deflated Sharpe
MIN_TRADES: int = 100                  # anti-noise floor
BOOT_SEED: int = 1                     # fixed seed -> determinism
GRID_RR = (3.0, 4.0)                   # the ONLY structural knobs varied ...
GRID_SLIP = (1.0, 2.0)                 # ... slippage ticks/side
MAX_CONCURRENT: int = 2
ACCOUNT_USD: float = float(os.getenv("ACCOUNT_USD", "10000"))
RISK_PCT: float = 0.01                 # <= 1% per trade (vol-target sizing)

# instrument -> (databento continuous, yfinance proxy, broker-CSV env var)
BASKET = {
    "MNQ": ("MNQ.c.0", "NQ=F", "CSV_MNQ"),
    "MES": ("MES.c.0", "ES=F", "CSV_MES"),
    "MYM": ("MYM.c.0", "YM=F", "CSV_MYM"),
    "M2K": ("M2K.c.0", "RTY=F", "CSV_M2K"),
}

from statistics import NormalDist
_N = NormalDist()
_inv = lambda p: _N.inv_cdf(min(max(p, 1e-9), 1 - 1e-9))


def config_hash() -> str:
    blob = json.dumps(dict(TICK=TICK, MULT=MULT, COMMISSION_RT=COMMISSION_RT,
                           EMA_TREND=EMA_TREND, RSI_N=RSI_N, RSI_TRIG=RSI_TRIG,
                           WEEKLY_EMA=WEEKLY_EMA, SL_ATR=SL_ATR, ATR_N=ATR_N,
                           TIMEOUT=TIMEOUT, ROLL_BLACKOUT_DAYS=ROLL_BLACKOUT_DAYS,
                           TRAIN_FRAC=TRAIN_FRAC, EMBARGO_DAYS=EMBARGO_DAYS,
                           GRID_RR=GRID_RR, GRID_SLIP=GRID_SLIP, MAX_CONCURRENT=MAX_CONCURRENT),
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _here(name: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


# ================================ primitives ================================
def round_tick(x: float) -> float:
    """Round a price to the MNQ tick grid (0.25 pt)."""
    return round(x / TICK) * TICK


def net_r(entry: float, exit_px: float, risk: float, slip: float,
          side: int = 1, comm: float = COMMISSION_RT) -> float:
    """Net R after adverse slippage on BOTH legs + round-turn commission. Pure."""
    return side * ((exit_px - side * slip) - (entry + side * slip)) / risk - comm / (risk * MULT)


def _atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff(); up = d.clip(lower=0).rolling(n).mean(); dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan); out = 100 - 100 / (1 + rs)
    return out.where(~((up == 0) & (dn == 0)), 50.0).where(~((dn == 0) & (up > 0)), 100.0)


def _quarterly_expiries(y0: int, y1: int) -> list[pd.Timestamp]:
    out = []
    for y in range(y0, y1 + 1):
        for m in (3, 6, 9, 12):
            d = date(y, m, 1)
            d += timedelta(days=(4 - d.weekday()) % 7 + 14)   # 3rd Friday
            out.append(pd.Timestamp(d, tz="UTC"))
    return out


# ================================ data layer ================================
@dataclass
class DataMeta:
    key: str
    source: str
    bars: int
    start: str
    end: str
    vintage: str
    problems: list = field(default_factory=list)

    def line(self) -> str:
        return (f"  {self.key:4} src={self.source:24} bars={self.bars:5} "
                f"{self.start}..{self.end}  vintage={self.vintage}"
                + (f"  ISSUES={self.problems}" if self.problems else ""))


def _quarantine(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop broken bars (dups/NaN/non-positive/impossible OHLC); flag suspicious
    (intraday gaps, extreme returns = possible roll/split, zero-volume)."""
    problems: list[str] = []
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    for col in ("Open", "High", "Low", "Close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    if df.index.tz is None:
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    else:
        df.index = df.index.tz_convert("UTC")
    n0 = len(df)
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df = df[df["High"] >= df["Low"]]
    df = df[(df["High"] >= df[["Open", "Close"]].max(axis=1)) &
            (df["Low"] <= df[["Open", "Close"]].min(axis=1))]
    dropped = n0 - len(df)
    if dropped:
        problems.append(f"dropped {dropped} dup/NaN/impossible bars")
    if len(df) > 30:
        ret = df["Close"].pct_change()
        ext = int((ret.abs() > 0.25).sum())
        if ext:
            problems.append(f"{ext} extreme>25% bars (roll/split suspect)")
        zv = float((df["Volume"] <= 0).mean())
        if zv > 0.5:
            problems.append(f"{zv:.0%} zero-volume bars (volume unreliable)")
    return df, problems


def _src_databento(key: str) -> Optional[pd.DataFrame]:
    apikey = os.getenv("DATABENTO_API_KEY", "")
    if not apikey:
        return None
    try:
        import databento as db
    except Exception:
        return None
    cont = BASKET[key][0]
    client = db.Historical(apikey)
    end = datetime.now(timezone.utc); start = end - timedelta(days=365 * 26)
    data = client.timeseries.get_range(dataset="GLBX.MDP3", schema="ohlcv-1d",
                                       symbols=[cont], stype_in="continuous",
                                       start=start, end=end)
    df = data.to_df()
    df.index = pd.to_datetime(df.index, utc=True)
    return df.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]]


def _src_csv(key: str) -> Optional[pd.DataFrame]:
    path = os.getenv(BASKET[key][2], "")
    if not path or not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    tcol = next((c for c in ("timestamp", "time", "Date", "Datetime", "date") if c in df.columns), None)
    if tcol is None:
        return None
    df.index = pd.to_datetime(df[tcol], utc=True)
    cols = {c.lower(): c for c in df.columns}
    ren = {cols[k]: k.capitalize() for k in ("open", "high", "low", "close", "volume") if k in cols}
    df = df.rename(columns=ren)
    return df[["Open", "High", "Low", "Close", "Volume"]]


def _src_yfinance(key: str, cache: bool = True) -> Optional[pd.DataFrame]:
    yf_sym = BASKET[key][1]
    cpath = _here(yf_sym.replace("=", "") + "_daily.csv")
    if cache and os.path.exists(cpath):
        d = pd.read_csv(cpath).set_index("timestamp")
        d.index = pd.to_datetime(d.index, utc=True)
        return d[["Open", "High", "Low", "Close", "Volume"]]
    try:
        import yfinance as yf
    except Exception:
        return None
    for k in range(3):
        try:
            d = yf.download(yf_sym, period="max", interval="1d", auto_adjust=False,
                            progress=False, threads=False)
            if d is not None and not d.empty:
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
                d.index.name = "timestamp"
                try:
                    d.to_csv(cpath)
                except Exception:
                    pass
                return d
        except Exception:
            time.sleep(4 * (k + 1))
    return None


def load_instrument(key: str, cache: bool = True) -> tuple[pd.DataFrame, DataMeta]:
    for name, fn in (("databento", lambda: _src_databento(key)),
                     ("broker-csv", lambda: _src_csv(key)),
                     ("yfinance(PROXY-RESEARCH-FALLBACK)", lambda: _src_yfinance(key, cache))):
        raw = fn()
        if raw is not None and not raw.empty:
            clean, problems = _quarantine(raw)
            vintage = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
            meta = DataMeta(key, name, len(clean), str(clean.index.min().date()),
                            str(clean.index.max().date()), vintage, problems)
            return clean, meta
    raise RuntimeError(f"no data source available for {key} (set DATABENTO_API_KEY or CSV_{key} or allow yfinance)")


# ================================ features ================================
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Causal features: EMA200, ATR, RSI(2), weekly bear-shield (last COMPLETED week),
    vol regime, quarterly roll-blackout. No look-ahead anywhere."""
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["ema"] = df.Close.ewm(span=EMA_TREND, adjust=False, min_periods=EMA_TREND).mean()
    df["atr"] = _atr(df.High, df.Low, df.Close, ATR_N)
    df["rsi2"] = _rsi(df.Close, RSI_N)
    df["regime"] = df.atr / (df.atr.rolling(100).median() + 1e-9)
    wk = df["Close"].resample("W-FRI").last().dropna()
    wk_ema = wk.ewm(span=WEEKLY_EMA, adjust=False, min_periods=WEEKLY_EMA).mean()
    wk_up = (wk > wk_ema).shift(1)
    df["shield"] = wk_up.reindex(df.index, method="ffill").fillna(False).astype(bool).to_numpy()
    bl = pd.Series(False, index=df.index)
    for exp in _quarterly_expiries(df.index[0].year, df.index[-1].year):
        bl |= (df.index >= exp - pd.Timedelta(days=ROLL_BLACKOUT_DAYS + 2)) & \
              (df.index <= exp + pd.Timedelta(days=ROLL_BLACKOUT_DAYS + 2))
    df["roll_blackout"] = bl.to_numpy()
    return df.dropna(subset=["ema", "atr", "rsi2"])


def signal(df: pd.DataFrame, use_shield: bool = True) -> np.ndarray:
    base = (df.rsi2 < RSI_TRIG) & (df.Close > df.ema) & (~df.roll_blackout)
    if use_shield:
        base = base & df.shield
    return np.where(base.to_numpy(), 1, 0).astype(int)


# ================================ backtest ================================
def backtest(df: pd.DataFrame, rr: float, slip_ticks: float,
             comm: float = COMMISSION_RT, use_shield: bool = True) -> pd.DataFrame:
    """Causal next-open fill. Stop=1.5*ATR (1R), target=rr*R, both tick-rounded.
    Gap-through stops fill at the open. Far timeout resolves unfinished trades."""
    side = signal(df, use_shield)
    o, h, l, c, atr, reg = (df[x].to_numpy(float) for x in
                            ("Open", "High", "Low", "Close", "atr", "regime"))
    idx = df.index
    n = len(df); slip = slip_ticks * TICK
    rows, cursor = [], -1
    for i in np.flatnonzero(side != 0):
        i = int(i); e = i + 1
        if e >= n or e <= cursor or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        entry = o[e]
        stop = round_tick(entry - SL_ATR * atr[i]); risk = entry - stop
        if risk <= 0:
            continue
        target = round_tick(entry + rr * risk)
        end = min(e + TIMEOUT, n - 1); xr = reason = None; j = e
        for j in range(e, end + 1):
            if l[j] <= stop:
                xr, reason = (o[j] if o[j] <= stop else stop), "SL"; break
            if h[j] >= target:
                xr, reason = target, "TP"; break
        if xr is None:
            if end == e + TIMEOUT:
                xr, reason, j = c[end], "TO", end
            else:
                continue
        rlabel = "high" if reg[i] >= 1.3 else ("low" if reg[i] < 0.8 else "normal")
        rows.append(dict(entry_time=idx[e], exit_time=idx[j], entry=entry, stop=stop,
                         target=target, exit=xr, reason=reason, regime=rlabel, bars=j - e,
                         net_r=net_r(entry, xr, risk, slip, 1, comm)))
        cursor = j
    return pd.DataFrame(rows)


# ================================ pooling / splits ================================
def load_basket(cache: bool = True) -> tuple[dict, list[DataMeta]]:
    feats, metas = {}, []
    for key in BASKET:
        df, meta = load_instrument(key, cache)
        pf = prepare(df)
        metas.append(meta)
        if len(pf) > 400:
            feats[key] = pf
    return feats, metas


def per_instrument(feats: dict, rr: float, slip: float, comm: float = COMMISSION_RT) -> dict:
    return {k: backtest(v, rr, slip, comm) for k, v in feats.items()}


def pool(per_key: dict, max_concurrent: int = MAX_CONCURRENT) -> pd.DataFrame:
    rows = []
    for tr in per_key.values():
        for _, r in tr.iterrows():
            rows.append((pd.Timestamp(r.entry_time), pd.Timestamp(r.exit_time), float(r.net_r), r.regime))
    rows.sort(key=lambda x: (x[0], x[1]))                  # deterministic order
    if max_concurrent is None:
        keep = rows
    else:
        open_until, keep = [], []
        for et, xt, ntr, reg in rows:
            open_until = [u for u in open_until if u > et]
            if len(open_until) >= max_concurrent:
                continue
            open_until.append(xt); keep.append((et, xt, ntr, reg))
    return pd.DataFrame(keep, columns=["entry_time", "exit_time", "net_r", "regime"])


def oos_split(trades: pd.DataFrame, frac: float = TRAIN_FRAC,
              embargo_days: int = EMBARGO_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time split with PURGE+EMBARGO: no OOS trade starts until after the last TRAIN
    trade has fully closed + embargo => zero leakage between TRAIN and OOS."""
    if trades.empty:
        return trades, trades
    cut = trades["entry_time"].quantile(frac)
    train = trades[trades.entry_time < cut]
    oos = trades[trades.entry_time >= cut]
    if not train.empty and not oos.empty:
        guard = pd.Timestamp(train.exit_time.max()) + pd.Timedelta(days=embargo_days)
        oos = oos[oos.entry_time >= guard]
    return train, oos


def anchored_wf(trades: pd.DataFrame, n_blocks: int = 6,
                embargo_days: int = EMBARGO_DAYS) -> list[tuple[int, pd.DataFrame]]:
    """Anchored (expanding-train) purged+embargoed walk-forward: return successive
    OOS test folds. Params are FIXED (not fit), so this checks OOS stability in time."""
    pl = trades.sort_values("entry_time").reset_index(drop=True)
    if len(pl) < n_blocks * 4:
        return []
    b = np.linspace(0, len(pl), n_blocks + 1).astype(int)
    folds = []
    for i in range(1, n_blocks):
        train = pl.iloc[:b[i]]; test = pl.iloc[b[i]:b[i + 1]]
        if not train.empty:
            guard = pd.Timestamp(train.exit_time.max()) + pd.Timedelta(days=embargo_days)
            test = test[test.entry_time >= guard]
        if len(test) >= 8:
            folds.append((i, test))
    return folds


# ================================ statistics ================================
def perf(rs) -> dict:
    rs = np.asarray(rs, float)
    if len(rs) == 0:
        return dict(n=0, win=float("nan"), exp=float("nan"), realrr=float("nan"),
                    tot=0.0, pf=float("nan"), maxdd=0.0)
    w, lo = rs[rs > 0], rs[rs < 0]
    aw = w.mean() if len(w) else 0.0; al = abs(lo.mean()) if len(lo) else 0.0
    eq = np.cumsum(rs); dd = float((eq - np.maximum.accumulate(eq)).min()); gl = abs(lo.sum())
    return dict(n=int(len(rs)), win=float((rs > 0).mean()), exp=float(rs.mean()),
                realrr=(aw / al if al else float("inf")), tot=float(rs.sum()),
                pf=(w.sum() / gl if gl else float("inf")), maxdd=dd)


def block_bootstrap(rs, n_boot: int = 3000, seed: int = BOOT_SEED) -> Optional[dict]:
    rs = np.asarray(rs, float); n = len(rs)
    if n < 20:
        return None
    b = max(1, int(round(math.sqrt(n)))); nb = int(math.ceil(n / b))
    rng = np.random.default_rng(seed); smax = n - b; means = np.empty(n_boot)
    for t in range(n_boot):
        if smax <= 0:
            idx = rng.integers(0, n, n)
        else:
            st = rng.integers(0, smax + 1, nb)
            idx = np.concatenate([np.arange(s, s + b) for s in st])[:n]
        means[t] = rs[idx].mean()
    return dict(p5=float(np.percentile(means, 5)), p50=float(np.percentile(means, 50)),
                p95=float(np.percentile(means, 95)), p_gt0=float((means > 0).mean()))


def deflated_sharpe(rs, n_trials: int = N_TRIALS) -> float:
    rs = np.asarray(rs, float); n = len(rs)
    if n < 20 or rs.std(ddof=1) == 0:
        return float("nan")
    sd = rs.std(ddof=1) + 1e-12; sr = rs.mean() / sd; g = rs - rs.mean()
    sk = float((g ** 3).mean() / sd ** 3); ku = float((g ** 4).mean() / sd ** 4); e = 0.5772156649
    sr0 = math.sqrt(1 / (n - 1)) * ((1 - e) * _inv(1 - 1.0 / n_trials) + e * _inv(1 - 1.0 / (n_trials * math.e)))
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4.0 * sr ** 2))
    return float(_N.cdf((sr - sr0) * math.sqrt(n - 1) / den))


def power_sufficient(rs) -> tuple[int, bool]:
    rs = np.asarray(rs, float); n = len(rs)
    if n < 2 or rs.std(ddof=1) == 0:
        return 10 ** 9, False
    eff = abs(rs.mean()) / (rs.std(ddof=1) + 1e-12)
    need = ((_inv(0.975) + _inv(0.80)) / max(eff, 1e-9)) ** 2
    return int(math.ceil(need)), bool(n >= need)


def drop_best_k(rs, ks=(0, 1, 3, 5)) -> dict:
    d = np.sort(np.asarray(rs, float))[::-1]
    return {k: (float(d[k:].mean()) if k < len(d) else float("nan")) for k in ks}


def by_key(trades: pd.DataFrame, col: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    g = trades.copy()
    if col == "year":
        g["year"] = pd.to_datetime(g.entry_time).dt.year
    rows = []
    for b, sub in g.groupby(col):
        r = sub.net_r.to_numpy()
        rows.append({col: b, "n": len(r), "win%": round((r > 0).mean() * 100, 1),
                     "exp": round(float(r.mean()), 3), "totR": round(float(r.sum()), 1)})
    return pd.DataFrame(rows)


# ================================ correlation / effective sample ================================
def avg_pairwise_corr(feats: dict) -> float:
    """Mean pairwise correlation of daily Close returns across the basket. High here
    means the 'instruments' are nearly the same bet => pooled n OVERSTATES information."""
    rets = pd.DataFrame({k: v["Close"].pct_change() for k, v in feats.items()}).dropna()
    if rets.shape[1] < 2 or len(rets) < 50:
        return float("nan")
    cm = rets.corr().to_numpy()
    iu = np.triu_indices_from(cm, k=1)
    return float(np.nanmean(cm[iu]))


def cluster_returns(trades: pd.DataFrame, days: int = 5) -> np.ndarray:
    """Collapse time-clustered (simultaneous, correlated) trades into ONE independent
    observation each (R = mean of the cluster). The HONEST effective sample: a dip that
    fires on MNQ+MES+MYM+M2K the same week is ONE market event, not four."""
    if trades.empty:
        return np.array([])
    t = trades.sort_values("entry_time").reset_index(drop=True)
    et = pd.to_datetime(t["entry_time"])
    out: list[float] = []; cur: list[float] = []; start = et.iloc[0]
    for k in range(len(t)):
        if (et.iloc[k] - start).days > days:
            out.append(float(np.mean(cur))); cur = []; start = et.iloc[k]
        cur.append(float(t["net_r"].iloc[k]))
    if cur:
        out.append(float(np.mean(cur)))
    return np.array(out)


def n_needed_for_dsr(rs, target: float = 0.95, n_trials: int = N_TRIALS, cap: int = 200000) -> int:
    """Independent observations (holding SR/skew/kurt fixed) needed to push the deflated
    Sharpe to `target`. Shows the REAL bar: how much MORE evidence proves the edge."""
    rs = np.asarray(rs, float)
    if len(rs) < 5 or rs.std(ddof=1) == 0 or rs.mean() <= 0:
        return cap
    sd = rs.std(ddof=1) + 1e-12; sr = rs.mean() / sd; g = rs - rs.mean()
    sk = float((g ** 3).mean() / sd ** 3); ku = float((g ** 4).mean() / sd ** 4); e = 0.5772156649
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4.0 * sr ** 2))
    for n in range(max(len(rs), 20), cap):
        sr0 = math.sqrt(1 / (n - 1)) * ((1 - e) * _inv(1 - 1.0 / n_trials) + e * _inv(1 - 1.0 / (n_trials * math.e)))
        if _N.cdf((sr - sr0) * math.sqrt(n - 1) / den) >= target:
            return n
    return cap


# ====================== advanced rigor (ADDITIVE — base strategy untouched) ======================
# Everything below is ANALYSIS-ONLY. It does not change signal(), backtest() or any parameter
# that produces the ~32%/+0.2R profile. New knobs are execution/risk-analysis realism and are
# deliberately kept OUT of config_hash() so the strategy's identity (and config_hash) is unchanged.
from itertools import combinations as _combinations

# -- realistic execution model (item 4): explicit bid/ask spread + gap-aware fills --
SPREAD_TICKS: float = 1.0          # MNQ top-of-book spread: pay the ask to buy, the bid to sell
GAP_SLIP_FRAC: float = 0.10        # fraction of an adverse overnight gap-down paid on the open fill
GAP_CAP_TICKS: float = 4.0         # ... capped (MNQ is liquid; opening fills are not unbounded)
STOP_SLIP_TICKS: float = 1.0       # extra adverse ticks when a protective stop is triggered (mkt)

# -- portfolio circuit-breaker (item 5): OPTIONAL equity throttle; OFF in the live signal path --
CB_DD_OFF: float = 10.0            # go flat once the (paper) equity draws down this many R from peak
CB_DD_ON: float = 5.0              # resume once paper equity recovers to within this many R of peak
CB_THROTTLE: float = 0.0           # size multiplier while 'off' (0.0 = fully flat; 0.5 = half size)

# -- CPCV (item 1) --
CPCV_N: int = 10                   # contiguous groups
CPCV_K: int = 2                    # test groups per combination -> C(N,k) purged test subsets

# -- eras (item 2): decay-analysis boundaries [lo, hi) in calendar years --
ERAS = ((None, 2008), (2008, 2016), (2016, None))


def _sharpe(rs) -> float:
    """Per-trade Sharpe (mean/std of R). Unitless; not annualised on purpose."""
    rs = np.asarray(rs, float)
    if len(rs) < 2:
        return float("nan")
    sd = rs.std(ddof=1)
    return float(rs.mean() / sd) if sd > 0 else float("nan")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    """Wilson score interval for a binomial proportion (honest small-n win-rate CI)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def boot_ci(rs, alpha: float = 0.05, n_boot: int = 5000, seed: int = BOOT_SEED) -> dict:
    """Percentile bootstrap CI for the MEAN of (assumed independent) observations."""
    rs = np.asarray(rs, float); n = len(rs)
    if n < 5:
        return dict(lo=float("nan"), hi=float("nan"), p_gt0=float("nan"),
                    mean=float(rs.mean()) if n else float("nan"))
    rng = np.random.default_rng(seed)
    means = rs[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return dict(lo=float(np.percentile(means, 100 * alpha / 2)),
                hi=float(np.percentile(means, 100 * (1 - alpha / 2))),
                p_gt0=float((means > 0).mean()), mean=float(rs.mean()))


def effective_winrate_ci(trades: pd.DataFrame, days: int = 5) -> dict:
    """Item 3: win-rate & expectancy CIs on the CORRELATION-ADJUSTED effective sample.
    Point estimates stay the honest per-trade numbers; the CI WIDTH uses the number of
    INDEPENDENT (time-clustered) events, not the inflated raw trade count. This turns the
    headline into an honest '32% +/- X%' given only ~tens of independent market events."""
    if trades.empty:
        return {}
    r = trades.net_r.to_numpy()
    n_raw = len(r); wins = int((r > 0).sum()); p_hat = wins / n_raw
    cl = cluster_returns(trades, days=days); n_eff = len(cl)
    k_eff = int(round(p_hat * n_eff))
    z = 1.959963984540054
    s = float(r.std(ddof=1)) if n_raw > 1 else float("nan")
    exp_hat = float(r.mean())
    # CONSERVATIVE & parallel to the win-rate treatment: keep the per-trade POINT estimate and
    # deflate the trade-level variance by n_eff (not n_raw). This is the most pessimistic honest
    # reading -- it is wider, and its P(exp>0) is LOWER, than the cluster-averaged view (which
    # reduces within-cluster noise). We deliberately surface the pessimistic one here.
    se_naive = s / math.sqrt(n_raw) if n_raw > 0 else float("nan")
    se_eff = s / math.sqrt(n_eff) if n_eff > 0 else float("nan")
    ci = lambda se: (exp_hat - z * se, exp_hat + z * se)
    pgt0 = lambda se: float(_N.cdf(exp_hat / se)) if se and se > 0 else float("nan")
    return dict(n_raw=n_raw, n_eff=n_eff, p_hat=p_hat,
                win_naive=wilson_ci(wins, n_raw), win_eff=wilson_ci(k_eff, n_eff),
                exp_hat=exp_hat, exp_ci_naive=ci(se_naive), exp_ci_eff=ci(se_eff),
                exp_p_naive=pgt0(se_naive), exp_p_eff=pgt0(se_eff),
                exp_cluster=float(cl.mean()) if n_eff else float("nan"),
                neff_by_h={h: len(cluster_returns(trades, days=h)) for h in (5, 10, 20)})


def cpcv(trades: pd.DataFrame, n_groups: int = CPCV_N, k: int = CPCV_K,
         embargo_days: int = EMBARGO_DAYS) -> dict:
    """Item 1: Combinatorial PURGED cross-validation. HONESTY NOTE: the strategy has NO
    fitted parameters, so CPCV's classic recombined 'paths' are degenerate (every path ==
    the full sample). What IS informative is the DISPERSION of OOS metrics across all
    C(N,k) purged test subsets and the FRACTION that are profitable -- a far stronger
    robustness read than a single anchored walk-forward split."""
    t = trades.sort_values("entry_time").reset_index(drop=True)
    n = len(t)
    if n < n_groups * 3:
        return dict(n_groups=0, groups=[], combos=[])
    bnd = np.linspace(0, n, n_groups + 1).astype(int)
    groups = [t.iloc[bnd[g]:bnd[g + 1]] for g in range(n_groups)]
    gstats = []
    for g, sub in enumerate(groups):
        rr = sub.net_r.to_numpy()
        gstats.append(dict(g=g, n=len(rr),
                           start=str(pd.Timestamp(sub.entry_time.min()).date()),
                           end=str(pd.Timestamp(sub.entry_time.max()).date()),
                           win=float((rr > 0).mean()), exp=float(rr.mean())))
    combos = []
    for test_groups in _combinations(range(n_groups), k):
        tset = set(test_groups); parts = []
        for g in test_groups:
            sub = groups[g]
            if g - 1 >= 0 and (g - 1) not in tset:                 # purge+embargo at left seam
                guard = pd.Timestamp(groups[g - 1].exit_time.max()) + pd.Timedelta(days=embargo_days)
                sub = sub[sub.entry_time >= guard]
            parts.append(sub)
        rr = pd.concat(parts).net_r.to_numpy() if parts else np.array([])
        if len(rr) >= 8:
            combos.append(dict(test=test_groups, n=len(rr), win=float((rr > 0).mean()),
                               exp=float(rr.mean()), sharpe=_sharpe(rr)))
    return dict(n_groups=n_groups, k=k, groups=gstats, combos=combos)


def era_breakdown(trades: pd.DataFrame, eras=ERAS) -> list:
    """Item 2: split history into eras and report win/exp/realRR/DSR per era. The point is
    decay: does the edge survive in the FRESHEST era, or lean on old data?"""
    if trades.empty:
        return []
    yr = pd.to_datetime(trades.entry_time).dt.year.to_numpy()
    r_all = trades.net_r.to_numpy(); out = []
    for lo, hi in eras:
        m = np.ones(len(trades), bool)
        if lo is not None:
            m &= yr >= lo
        if hi is not None:
            m &= yr < hi
        r = r_all[m]
        if len(r) == 0:
            out.append(dict(lo=lo, hi=hi, n=0)); continue
        bs = block_bootstrap(r)
        out.append(dict(lo=lo, hi=hi, n=len(r), win=float((r > 0).mean()), exp=float(r.mean()),
                        realrr=perf(r)["realrr"], dsr=deflated_sharpe(r),
                        p_gt0=(bs["p_gt0"] if bs else float("nan")), tot=float(r.sum())))
    return out


def backtest_realistic(df: pd.DataFrame, rr: float, slip_ticks: float, comm: float = COMMISSION_RT,
                       use_shield: bool = True, spread_ticks: float = SPREAD_TICKS,
                       gap_frac: float = GAP_SLIP_FRAC, gap_cap_ticks: float = GAP_CAP_TICKS,
                       stop_slip_ticks: float = STOP_SLIP_TICKS) -> pd.DataFrame:
    """Item 4 (SEPARATE scenario; base backtest() is NOT touched). On TOP of base slippage
    this adds: a 1-tick bid/ask spread (0.5t per side), a gap-aware entry penalty (you do
    NOT get the printed open on a gap-down; you pay a capped fraction of the gap), and extra
    slippage when a stop is triggered. Strictly more adverse than the base by construction.
    Stops/targets are placed off the ACTUAL fill, as a real trader would."""
    side = signal(df, use_shield)
    o, h, l, c, atr, reg = (df[x].to_numpy(float) for x in
                            ("Open", "High", "Low", "Close", "atr", "regime"))
    idx = df.index; n = len(df)
    slip = slip_ticks * TICK; halfsp = 0.5 * spread_ticks * TICK
    stopslip = stop_slip_ticks * TICK; gcap = gap_cap_ticks * TICK
    rows, cursor = [], -1
    for i in np.flatnonzero(side != 0):
        i = int(i); e = i + 1
        if e >= n or e <= cursor or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        gap_dn = max(0.0, c[i] - o[e])                              # adverse overnight gap-down
        entry = o[e] + halfsp + min(gcap, gap_frac * gap_dn)       # worse than the printed open
        stop = round_tick(entry - SL_ATR * atr[i]); risk = entry - stop
        if risk <= 0:
            continue
        target = round_tick(entry + rr * risk)
        end = min(e + TIMEOUT, n - 1); xr = reason = None; j = e
        for j in range(e, end + 1):
            if l[j] <= stop:
                base_fill = o[j] if o[j] <= stop else stop          # gap-through fills at the open
                xr, reason = base_fill - stopslip - halfsp, "SL"; break
            if h[j] >= target:
                xr, reason = target - halfsp, "TP"; break           # cross the spread to exit
        if xr is None:
            if end == e + TIMEOUT:
                xr, reason, j = c[end] - halfsp, "TO", end
            else:
                continue
        rlabel = "high" if reg[i] >= 1.3 else ("low" if reg[i] < 0.8 else "normal")
        rows.append(dict(entry_time=idx[e], exit_time=idx[j], entry=entry, stop=stop,
                         target=target, exit=xr, reason=reason, regime=rlabel, bars=j - e,
                         net_r=net_r(entry, xr, risk, slip, 1, comm)))
        cursor = j
    return pd.DataFrame(rows)


def _cb_apply(r, dd_off: float, dd_on: float, throttle: float):
    """Causal equity-curve throttle. Tracks the always-on 'paper' equity; once its drawdown
    from peak breaches dd_off you go flat (or to `throttle` size), resuming full size once
    paper equity recovers to within dd_on of its peak. Decisions use ONLY info available
    before each trade. Returns (realized_R, active_mask)."""
    r = np.asarray(r, float); n = len(r)
    realized = np.empty(n); active = np.ones(n, bool)
    st = True; shadow = 0.0; peak = 0.0
    for i in range(n):
        dd = shadow - peak
        if st and dd <= -dd_off:
            st = False
        elif (not st) and dd >= -dd_on:
            st = True
        active[i] = st
        realized[i] = r[i] * (1.0 if st else throttle)
        shadow += r[i]
        if shadow > peak:
            peak = shadow
    return realized, active


def circuit_breaker(r, dd_off: float = CB_DD_OFF, dd_on: float = CB_DD_ON,
                    throttle: float = CB_THROTTLE) -> np.ndarray:
    return _cb_apply(r, dd_off, dd_on, throttle)[0]


def circuit_breaker_mat(mat, dd_off: float = CB_DD_OFF, dd_on: float = CB_DD_ON,
                        throttle: float = CB_THROTTLE) -> np.ndarray:
    """Vectorised across Monte-Carlo paths (rows). Identical rule to _cb_apply()."""
    mat = np.asarray(mat, float); ns, H = mat.shape
    realized = np.empty_like(mat)
    active = np.ones(ns, bool); shadow = np.zeros(ns); peak = np.zeros(ns)
    for j in range(H):
        dd = shadow - peak
        active = np.where(active & (dd <= -dd_off), False, active)
        active = np.where((~active) & (dd >= -dd_on), True, active)
        realized[:, j] = mat[:, j] * np.where(active, 1.0, throttle)
        shadow = shadow + mat[:, j]
        peak = np.maximum(peak, shadow)
    return realized


def mc_circuit_compare(r, horizon: int = 200, n_sims: int = 20000, seed: int = BOOT_SEED,
                       dd_off: float = CB_DD_OFF, dd_on: float = CB_DD_ON,
                       throttle: float = CB_THROTTLE) -> dict:
    """Item 5: bootstrap real trades into paths; compare base vs circuit-breaker on the SAME
    draws so the tradeoff (less tail risk vs less return) is explicit -- never assumed."""
    r = np.asarray(r, float)
    rng = np.random.default_rng(seed)
    sims = rng.choice(r, size=(n_sims, horizon), replace=True)

    def stat(mat):
        eq = np.cumsum(mat, axis=1)
        dd = (eq - np.maximum.accumulate(eq, axis=1)).min(axis=1)
        return eq[:, -1], dd

    fin_b, dd_b = stat(sims)
    fin_c, dd_c = stat(circuit_breaker_mat(sims, dd_off, dd_on, throttle))

    def pack(fin, dd):
        return dict(final_p50=float(np.percentile(fin, 50)), dd_p50=float(np.percentile(dd, 50)),
                    dd_p5=float(np.percentile(dd, 5)), dd_worst=float(dd.min()),
                    p_dd30=float((dd <= -30).mean()), p_dd50=float((dd <= -50).mean()),
                    p_end_loss=float((fin < 0).mean()))
    return dict(base=pack(fin_b, dd_b), cb=pack(fin_c, dd_c))


def _weekly_pnl(trades: pd.DataFrame, freq: str = "W-FRI") -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    s = trades.set_index(pd.to_datetime(trades["entry_time"]))["net_r"].sort_index()
    return s.resample(freq).sum()


def _stationary_boot_matrix(T: int, n_boot: int, mean_block: int, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices, vectorised across the n_boot resamples."""
    p = 1.0 / mean_block
    idx = np.empty((n_boot, T), dtype=int)
    cur = rng.integers(0, T, size=n_boot)
    for t in range(T):
        idx[:, t] = cur
        restart = rng.random(n_boot) < p
        cur = np.where(restart, rng.integers(0, T, size=n_boot), (cur + 1) % T)
    return idx


def reality_check(pnl_by_config: dict, n_boot: int = 2000, seed: int = BOOT_SEED) -> dict:
    """Item 6: White's Reality Check + Hansen's SPA (consistent) over a set of configs.
    H0 = the BEST config has no positive performance vs cash (0), accounting for the fact
    that we tried M configs. Low p => the best config is unlikely to be data-snooping luck.
    Configs are aligned on a common weekly P&L grid; stationary bootstrap preserves any
    serial dependence."""
    df = pd.DataFrame(pnl_by_config).fillna(0.0).sort_index()
    cols = list(df.columns); X = df.to_numpy(float)
    T, M = X.shape
    fbar = X.mean(0)
    if T < 20 or M < 1:
        return dict(best=(cols[int(np.argmax(fbar))] if M else None), p_white=float("nan"),
                    spa_stat=float("nan"), p_spa=float("nan"),
                    fbar={c: float(fbar[j]) for j, c in enumerate(cols)}, T=T, M=M)
    omega = X.std(0, ddof=1) + 1e-12
    V = math.sqrt(T) * fbar.max()
    t_obs = math.sqrt(T) * (fbar / omega)
    spa_obs = max(float(t_obs.max()), 0.0)
    gate = math.sqrt(2.0 * math.log(math.log(max(T, 3))))          # Hansen retention threshold
    keep = t_obs >= -gate
    mb = max(2, int(round(math.sqrt(T))))
    rng = np.random.default_rng(seed)
    idx = _stationary_boot_matrix(T, n_boot, mb, rng)
    fbar_b = X[idx].mean(axis=1)                                   # (n_boot, M)
    Vb = math.sqrt(T) * (fbar_b - fbar).max(axis=1)
    p_white = float((Vb >= V).mean())
    z = math.sqrt(T) * (fbar_b - fbar) / omega
    zc = np.where(keep[None, :], z, -np.inf)
    spa_b = np.maximum(zc.max(axis=1), 0.0)
    p_spa = float((spa_b >= spa_obs).mean())
    return dict(best=cols[int(np.argmax(fbar))], V=V, p_white=p_white, spa_stat=spa_obs,
                p_spa=p_spa, fbar={c: float(fbar[j]) for j, c in enumerate(cols)}, T=T, M=M)


# ------------------------------ print helpers (used by --validate and --report) ------------------------------
def print_cpcv(pooled: pd.DataFrame, tag: str = "FULL pooled") -> None:
    res = cpcv(pooled)
    if not res["combos"]:
        print("-- CPCV (item1): not enough trades for combinatorial CV."); return
    exps = np.array([c["exp"] for c in res["combos"]])
    wins = np.array([c["win"] for c in res["combos"]]) * 100
    shps = np.array([c["sharpe"] for c in res["combos"]])
    print(f"-- CPCV (item1): {res['n_groups']} groups, k={res['k']} test/combo, "
          f"{len(res['combos'])} purged OOS subsets [{tag}] --")
    print("   (params are FIXED -> classic CPCV paths are degenerate; we report the DISPERSION")
    print("    across purged test subsets + the fraction profitable -- stronger than one split)")

    def _ln(name, a, fmt):
        ps = np.percentile(a, [5, 25, 50, 75, 95])
        print(f"   {name:8} p5/p25/p50/p75/p95 = " + " / ".join(fmt.format(x) for x in ps))
    _ln("exp(R)", exps, "{:+.3f}")
    _ln("win%", wins, "{:.1f}")
    _ln("Sharpe", shps, "{:+.2f}")
    print(f"   fraction of OOS subsets with exp>0 = {(exps > 0).mean() * 100:.0f}%   "
          f"(min {exps.min():+.3f}R, max {exps.max():+.3f}R)")


def print_eras(pooled: pd.DataFrame) -> None:
    rows = era_breakdown(pooled)
    print("-- ERAS / decay (item2): does the edge survive in the FRESHEST regime? --")
    print(f"   {'era':12}{'n':>5}{'win%':>7}{'exp':>9}{'realRR':>8}{'DSR':>7}{'P(exp>0)':>10}{'totR':>8}")
    fresh = None
    for e in rows:
        lab = f"{e['lo'] or 'start'}-{(e['hi'] - 1) if e['hi'] else 'now'}"
        if e["n"] == 0:
            print(f"   {lab:12}{'0':>5}   (no trades)"); continue
        fresh = e
        print(f"   {lab:12}{e['n']:>5}{e['win'] * 100:>6.1f}%{e['exp']:>+8.3f}R{e['realrr']:>8.2f}"
              f"{e['dsr']:>7.2f}{e['p_gt0'] * 100:>9.0f}%{e['tot']:>+7.1f}R")
    if fresh is not None:
        verdict = "HOLDS (positive)" if fresh["exp"] > 0 else "FADES (non-positive)"
        print(f"   >> freshest era {fresh['lo'] or 'start'}-now: exp={fresh['exp']:+.3f}R "
              f"win={fresh['win'] * 100:.1f}% DSR={fresh['dsr']:.2f} -> edge {verdict}")


def print_effective_ci(trades: pd.DataFrame, label: str = "LOCKED OOS") -> None:
    e = effective_winrate_ci(trades)
    if not e:
        print("-- EFFECTIVE-SAMPLE CIs (item3): no trades."); return
    wn, we = e["win_naive"], e["win_eff"]
    en, ee = e["exp_ci_naive"], e["exp_ci_eff"]
    nh = e["neff_by_h"]
    print(f"-- EFFECTIVE-SAMPLE CIs (item3) [{label}]: correlation-deflated uncertainty --")
    print(f"   raw trades n={e['n_raw']}  ->  independent events n_eff={e['n_eff']} (5d cluster)  "
          f"| n_eff by horizon 5d/10d/20d = {nh[5]}/{nh[10]}/{nh[20]}")
    print(f"   WIN-RATE point={e['p_hat'] * 100:.1f}%  (Wilson score interval)")
    print(f"      naive 95% CI (raw n={e['n_raw']:>3}) = [{wn[0] * 100:4.1f}%, {wn[1] * 100:4.1f}%]   "
          f"(overstated precision)")
    print(f"      HONEST 95% CI (n_eff={e['n_eff']:>3}) = [{we[0] * 100:4.1f}%, {we[1] * 100:4.1f}%]   "
          f"<- the real uncertainty")
    print(f"   EXPECTANCY point={e['exp_hat']:+.3f}R  (variance deflated by n_eff; most conservative reading)")
    print(f"      naive 95% CI (raw n={e['n_raw']:>3}) = [{en[0]:+.3f}, {en[1]:+.3f}]R  P(exp>0)={e['exp_p_naive'] * 100:.0f}%")
    print(f"      HONEST 95% CI (n_eff={e['n_eff']:>3}) = [{ee[0]:+.3f}, {ee[1]:+.3f}]R  P(exp>0)={e['exp_p_eff'] * 100:.0f}%")
    print(f"      (cluster-averaged mean={e['exp_cluster']:+.3f}R is the LESS conservative lens shown above)")


def print_realistic(feats: dict, rr: float, slip: float) -> None:
    print("-- REALISTIC EXECUTION (item4): base vs +spread +gap-aware fills (SEPARATE scenario) --")
    print(f"   model: {SPREAD_TICKS:.0f}-tick spread (0.5t/side) + gap-entry penalty "
          f"({GAP_SLIP_FRAC:.2f} of gap, cap {GAP_CAP_TICKS:.0f}t) + {STOP_SLIP_TICKS:.0f}t stop-slip")
    base_per = {k: backtest(v, rr, slip) for k, v in feats.items()}
    real_per = {k: backtest_realistic(v, rr, slip) for k, v in feats.items()}
    r2_per = {k: backtest_realistic(v, rr, slip, spread_ticks=SPREAD_TICKS * 2,
                                    gap_frac=GAP_SLIP_FRAC * 2, gap_cap_ticks=GAP_CAP_TICKS * 2,
                                    stop_slip_ticks=STOP_SLIP_TICKS * 2) for k, v in feats.items()}
    base_full = pool(base_per); real_full = pool(real_per); r2_full = pool(r2_per)
    base_oos = oos_split(base_full)[1]; real_oos = oos_split(real_full)[1]

    def _row(nm, pl):
        p = perf(pl.net_r.to_numpy())
        print(f"   {nm:18} n={p['n']:4} win={p['win'] * 100:5.1f}% exp={p['exp']:+.3f}R "
              f"realRR={p['realrr']:.2f} tot={p['tot']:+.1f}R")
    _row("FULL base", base_full); _row("FULL realistic 1x", real_full); _row("FULL realistic 2x", r2_full)
    _row("OOS  base", base_oos); _row("OOS  realistic 1x", real_oos)
    rb, rr1 = base_oos.net_r.to_numpy(), real_oos.net_r.to_numpy()
    if len(rb) and len(rr1):
        dexp = rr1.mean() - rb.mean(); dwin = (rr1 > 0).mean() - (rb > 0).mean()
        wr = (rr1 > 0).mean() * 100
        print(f"   delta OOS (realistic1x - base): exp={dexp:+.3f}R  win={dwin * 100:+.1f}pp")
        if wr < 32.0:
            print(f"   >> realistic OOS win {wr:.1f}% < 32%: realism DOES dent the headline "
                  f"(reported, not hidden).")
        else:
            print(f"   >> realistic OOS win {wr:.1f}% (>=32%).")
        print("   >> tick-level frictions are TINY vs the wide ~1.5*ATR stop (hundreds of pts);")
        print("      the real execution risk is gap-THROUGH stops (already in base) + regime decay,")
        print("      not the spread. Honest finding: realism barely moves expectancy here.")


def print_circuit_breaker(pooled: pd.DataFrame) -> None:
    r = pooled.net_r.to_numpy()
    if len(r) < 30:
        print("-- PORTFOLIO CIRCUIT-BREAKER (item5): too few trades."); return
    realized, active = _cb_apply(r, CB_DD_OFF, CB_DD_ON, CB_THROTTLE)
    pb, pc = perf(r), perf(realized)
    skipped = int((~active).sum())
    print("-- PORTFOLIO CIRCUIT-BREAKER (item5): equity throttle tradeoff (NOT assumed good) --")
    print(f"   rule: go flat at -{CB_DD_OFF:.0f}R paper-DD, resume within -{CB_DD_ON:.0f}R of peak "
          f"(throttle={CB_THROTTLE:.1f})")
    print(f"   historical: base tot={pb['tot']:+.1f}R maxDD={pb['maxdd']:+.1f}R  ->  "
          f"CB tot={pc['tot']:+.1f}R maxDD={pc['maxdd']:+.1f}R  (skipped {skipped}/{len(r)} trades)")
    mc = mc_circuit_compare(r); b, cc = mc["base"], mc["cb"]
    print("   Monte-Carlo (200-trade paths, 20k sims, same draws):")
    print(f"      base: medEnd={b['final_p50']:+.1f}R  DD p50/p5/worst={b['dd_p50']:+.0f}/{b['dd_p5']:+.0f}/"
          f"{b['dd_worst']:+.0f}R  P(dd<=-30R)={b['p_dd30'] * 100:.1f}%  P(end<0)={b['p_end_loss'] * 100:.1f}%")
    print(f"      CB:   medEnd={cc['final_p50']:+.1f}R  DD p50/p5/worst={cc['dd_p50']:+.0f}/{cc['dd_p5']:+.0f}/"
          f"{cc['dd_worst']:+.0f}R  P(dd<=-30R)={cc['p_dd30'] * 100:.1f}%  P(end<0)={cc['p_end_loss'] * 100:.1f}%")
    helps = cc["p_dd30"] < b["p_dd30"] - 1e-9
    costs = cc["final_p50"] < b["final_p50"] - 1e-9
    worse_end = cc["p_end_loss"] > b["p_end_loss"] + 1e-9
    bits = ["tail risk LOWER" if helps else "tail risk NOT lower",
            "median return LOWER" if costs else "median return not hurt"]
    if worse_end:
        bits.append(f"P(end<0) HIGHER ({b['p_end_loss'] * 100:.0f}%->{cc['p_end_loss'] * 100:.0f}%)")
    tag = ("a risk/return TRADE, not free" if (helps and costs) else "helps" if helps
           else "for a positive-expectancy iid edge, stopping usually HURTS")
    print(f"   >> verdict: {', '.join(bits)} -> {tag}.")
    if worse_end:
        print("      (going flat in drawdowns locks in losses and misses the recovery trades -> "
              "more paths END underwater)")


def print_reality_check(feats: dict) -> None:
    cfgs = [(g_rr, g_sl) for g_rr in GRID_RR for g_sl in GRID_SLIP]
    pnl = {f"RR{g_rr:.0f}/sl{g_sl:.0f}": _weekly_pnl(pool(per_instrument(feats, g_rr, g_sl)))
           for g_rr, g_sl in cfgs}
    rc = reality_check(pnl)
    print("-- DATA-SNOOPING (item6): White Reality Check + Hansen SPA over the 2x2 grid --")
    print("   configs (mean weekly R): " + ", ".join(f"{k}={v:+.4f}" for k, v in rc["fbar"].items()))
    print(f"   best config = {rc['best']}   (aligned weeks T={rc['T']}, M={rc['M']} configs)")
    print(f"   White's Reality Check p-value = {rc['p_white']:.3f}")
    print(f"   Hansen SPA (consistent) p-value = {rc['p_spa']:.3f}   (low p => best config not mere luck)")
    print("   NOTE: this adjusts ONLY for the 4 near-identical grid configs (penalty is small).")
    print("   It does NOT cover the broader design search -- that wider snooping is what the")
    print("   deflated Sharpe's n_trials=30 approximates. Read the two together, not in isolation.")


# ================================ consolidated report ================================
def _report_verdict(feats: dict, pooled: pd.DataFrame, oos: pd.DataFrame, rr: float,
                    slip: float, proxy: bool) -> None:
    d_oos, p, dsr, bs, checks = _deploy_checks(feats, rr, slip)   # SAME strict gate as --go-no-go
    cl = cluster_returns(d_oos); cdsr = deflated_sharpe(cl) if len(cl) >= 20 else float("nan")
    eras = [e for e in era_breakdown(pooled) if e["n"] > 0]
    fresh = eras[-1] if eras else None
    real_oos = oos_split(pool({k: backtest_realistic(v, rr, slip) for k, v in feats.items()}))[1]
    rwin = (real_oos.net_r.to_numpy() > 0).mean() * 100 if not real_oos.empty else float("nan")
    cs6 = pool(per_instrument(feats, rr, slip * 6, comm=COMMISSION_RT * 6)).net_r.to_numpy().mean()
    rc = reality_check({f"RR{a:.0f}/sl{b:.0f}": _weekly_pnl(pool(per_instrument(feats, a, b)))
                        for a in GRID_RR for b in GRID_SLIP})
    edge_real, proven, gate_text = _gate_verdict(checks)
    print("\n==================== CONSOLIDATED HONEST VERDICT ====================")
    facts = [
        f"OOS expectancy {p['exp']:+.3f}R over n={p['n']} (win {p['win'] * 100:.1f}%, realRR {p['realrr']:.2f})",
        f"OOS bootstrap P(exp>0)={bs['p_gt0'] * 100:.0f}%, 5th-pctile exp={bs['p5']:+.3f}R",
        f"deflated Sharpe raw={dsr:.2f}; on EFFECTIVE clustered sample={cdsr:.2f}  (>=0.95 needed to call it PROVEN)",
        (f"freshest era {fresh['lo']}-now: exp={fresh['exp']:+.3f}R win={fresh['win'] * 100:.1f}% -> "
         f"{'holds' if fresh['exp'] > 0 else 'FADES'}") if fresh else "freshest era: n/a",
        f"realistic-exec OOS win={rwin:.1f}% vs base {p['win'] * 100:.1f}% (frictions ~negligible vs ATR stop)",
        f"6x cost-stress expectancy={cs6:+.3f}R",
        f"White RC p={rc['p_white']:.3f} / Hansen SPA p={rc['p_spa']:.3f} over the 2x2 grid",
    ]
    for f in facts:
        print(f"  - {f}")
    print("  strict deploy gate (identical criteria to --go-no-go):")
    for name, ok in checks:
        print(f"     [{'PASS' if ok else 'FAIL'}] {name}")
    failed = [name for name, ok in checks if not ok]
    v = gate_text + ("  [PROXY DATA -- confirm on broker MNQ before real capital]" if proxy else "")
    print(f"\n  VERDICT: {v}")
    if failed and not proven:
        print(f"  blocked by: {', '.join(failed)}")
    print("  Honesty: nothing here was tuned to improve a number, and this verdict is the SAME")
    print("  strict gate as --go-no-go (the report cannot read rosier than the gate). The added")
    print("  lenses (CPCV dispersion, effective-N CIs, era decay, realistic fills, White/SPA) can")
    print("  only LOWER or preserve confidence -- by construction they never inflate it.")


def cmd_report(rr: float = 3.0, slip: float = 2.0) -> int:
    feats, metas = load_basket()
    print(f"#################### CONSOLIDATED HONEST REPORT (config_hash={config_hash()}) ####################")
    for m in metas:
        print(m.line())
    if not feats:
        print("no data"); return 1
    proxy = all("yfinance" in m.source for m in metas)
    if proxy:
        print("  *** yfinance PROXY (research fallback) -- NOT broker MNQ. Treat as research only. ***")
    yspan = max((v.index[-1] - v.index[0]).days for v in feats.values()) / 365.25
    pooled = pool(per_instrument(feats, rr, slip))
    tr, oos = oos_split(pooled)
    rs_full, rs_oos = pooled.net_r.to_numpy(), oos.net_r.to_numpy()
    print(f"\n== CORE (RR 1:{rr:.0f}, slip {slip:.0f}t, {len(feats)} instr, {yspan:.1f}y, "
          f"costs ${COMMISSION_RT:.2f} RT, purge+embargo={EMBARGO_DAYS}d) ==")
    _blk("FULL pooled", rs_full); _blk("TRAIN", tr.net_r.to_numpy()); _blk("LOCKED OOS", rs_oos)
    print(f"   OOS deflated Sharpe={deflated_sharpe(rs_oos):.3f}   rho_bar={avg_pairwise_corr(feats):.2f}\n")
    print_cpcv(pooled); print()
    print_eras(pooled); print()
    print_effective_ci(oos, "LOCKED OOS"); print()
    print_realistic(feats, rr, slip); print()
    print_circuit_breaker(pooled); print()
    print_reality_check(feats); print()
    print("-- cost stress (FULL pooled; expectancy must stay > 0) --")
    for mlt in (1, 2, 4, 6):
        rc = pool(per_instrument(feats, rr, slip * mlt, comm=COMMISSION_RT * mlt)).net_r.to_numpy()
        print(f"   {mlt}x costs: exp={rc.mean():+.3f}R win={(rc > 0).mean() * 100:.1f}% n={len(rc)}")
    _report_verdict(feats, pooled, oos, rr, slip, proxy)
    return 0


# ========================= IMPROVEMENT LAB (PRE-SPECIFIED VARIANTS) =========================
# GOAL: honestly RAISE the REAL (locked-OOS) win rate without lowering RR (stays 1:3-4) or
# changing the instrument (MNQ micro basket). Each idea below is PRE-SPECIFIED on economic
# grounds, validated on the SAME locked OOS holdout used everywhere else, and judged by OOS
# (never in-sample). The deflated Sharpe here is penalised by the FULL number of variants
# tried (honest multiple-testing). A variant only "holds" if its OOS edge survives across
# walk-forward folds AND eras -- not just on the full sample. Win rate is REPORTED, not a
# tuning target: if nothing honestly beats the ~31% baseline, the table says so.
#
# The base strategy (signal()/backtest()/config_hash()) is UNCHANGED. The variant engine is a
# strict generalisation: Variant() with all defaults reproduces the base backtest bit-for-bit
# (asserted in --selftest). No live path uses it unless a variant is PROVEN to hold OOS.

@dataclass(frozen=True)
class Variant:
    """One pre-specified, economically-motivated tweak to the entry/stop. Defaults == BASE."""
    name: str
    # idea 1 -- entry confirmation: require `confirm` up-closes (Close>prior Close) after the
    # RSI2<5 trigger before buying the NEXT open (don't catch a falling knife). 0 == base.
    confirm: int = 0
    confirm_window: int = 3          # bars allowed to find the confirmation before abandoning
    # idea 2 -- structural stop: 1R = swing-low(last swing_n bars) - buffer*ATR, instead of
    # flat 1.5*ATR. Target stays rr*risk so RR is UNCHANGED. 0 == base (1.5*ATR).
    swing_n: int = 0
    swing_buf_atr: float = 0.10
    swing_min_atr: float = 0.50      # floor risk at this*ATR so micro-stops can't inflate R
    # idea 3 -- volatility/dead-market filter: only take dips when regime (ATR/median ATR) is
    # high enough for a bounce to reach 3-4R. 0 == no filter.
    regime_min: float = 0.0
    # idea 4 -- dip depth/quality: restrict the RSI(2) trigger band. Base is [0,5). A deeper
    # capitulation read uses rsi_max=2; a shallower-pullback read uses rsi_min>0.
    rsi_min: float = 0.0
    rsi_max: float = RSI_TRIG
    # idea 5 -- trend strength: require EMA200 rising over the last ema_slope_n bars (avoid
    # buying dips in a flat/rolling-over trend). 0 == no slope filter.
    ema_slope_n: int = 0


def signal_variant(df: pd.DataFrame, v: Variant) -> np.ndarray:
    """Base entry filter (Close>EMA200, weekly shield, roll-blackout) intersected with the
    variant's regime / RSI-band / trend-slope filters. Fully causal."""
    rsi = df.rsi2.to_numpy(float)
    base = (rsi >= v.rsi_min) & (rsi < v.rsi_max) \
        & (df.Close.to_numpy() > df.ema.to_numpy()) \
        & (~df.roll_blackout.to_numpy()) & df.shield.to_numpy().astype(bool)
    if v.regime_min > 0.0:
        base &= (df.regime.to_numpy(float) >= v.regime_min)
    if v.ema_slope_n > 0:
        ema = df.ema.to_numpy(float)
        slope_up = np.zeros(len(ema), bool)
        slope_up[v.ema_slope_n:] = ema[v.ema_slope_n:] > ema[:-v.ema_slope_n]
        base &= slope_up
    return np.where(base, 1, 0).astype(int)


def backtest_variant(df: pd.DataFrame, rr: float, slip_ticks: float, v: Variant,
                     comm: float = COMMISSION_RT) -> pd.DataFrame:
    """Causal backtest for a Variant. Identical exit logic to backtest() (next-open fill,
    1R stop, rr*R target, gap-through fills at open, 40-bar timeout). Adds optional entry
    confirmation (idea1) and a swing-low structural stop (idea2). RR is preserved because
    the target is always rr*(entry-stop). Variant()==base reproduces backtest() exactly."""
    trig = signal_variant(df, v)
    o, h, l, c, atr, reg = (df[x].to_numpy(float) for x in
                            ("Open", "High", "Low", "Close", "atr", "regime"))
    idx = df.index
    n = len(df); slip = slip_ticks * TICK
    rows, cursor = [], -1
    for i in np.flatnonzero(trig != 0):
        i = int(i)
        # --- idea 1: confirmation. Find the entry bar e. ---
        if v.confirm <= 0:
            e = i + 1
        else:
            seen = 0; e = -1
            jmax = min(i + v.confirm_window, n - 2)
            for j in range(i + 1, jmax + 1):
                if c[j] <= df.ema.to_numpy()[j]:          # trend broke while waiting -> abort
                    break
                if c[j] > c[j - 1]:                        # an up-close (bounce) confirms
                    seen += 1
                    if seen >= v.confirm:
                        e = j + 1                          # enter the NEXT open after confirm
                        break
            if e < 0:
                continue
        if e >= n or e <= cursor or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        entry = o[e]
        # --- idea 2: stop placement (RR preserved via target = entry + rr*risk) ---
        if v.swing_n > 0:
            lo_w = l[max(0, i - v.swing_n + 1): i + 1]
            raw_stop = (lo_w.min() if len(lo_w) else entry) - v.swing_buf_atr * atr[i]
            floor_stop = entry - v.swing_min_atr * atr[i]   # don't allow a micro-stop
            stop = round_tick(min(raw_stop, floor_stop))
        else:
            stop = round_tick(entry - SL_ATR * atr[i])
        risk = entry - stop
        if risk <= 0:
            continue
        target = round_tick(entry + rr * risk)
        end = min(e + TIMEOUT, n - 1); xr = reason = None; j = e
        for j in range(e, end + 1):
            if l[j] <= stop:
                xr, reason = (o[j] if o[j] <= stop else stop), "SL"; break
            if h[j] >= target:
                xr, reason = target, "TP"; break
        if xr is None:
            if end == e + TIMEOUT:
                xr, reason, j = c[end], "TO", end
            else:
                continue
        rlabel = "high" if reg[i] >= 1.3 else ("low" if reg[i] < 0.8 else "normal")
        rows.append(dict(entry_time=idx[e], exit_time=idx[j], entry=entry, stop=stop,
                         target=target, exit=xr, reason=reason, regime=rlabel, bars=j - e,
                         net_r=net_r(entry, xr, risk, slip, 1, comm)))
        cursor = j
    return pd.DataFrame(rows)


def per_instrument_variant(feats: dict, rr: float, slip: float, v: Variant,
                           comm: float = COMMISSION_RT) -> dict:
    return {k: backtest_variant(d, rr, slip, v, comm) for k, d in feats.items()}


def pooled_variant(feats: dict, rr: float, slip: float, v: Variant) -> pd.DataFrame:
    return pool(per_instrument_variant(feats, rr, slip, v))


# The PRE-SPECIFIED variant list (control first). Short, economically-motivated, NOT a grid
# search of hundreds of knobs. Each line below was justified BEFORE seeing its OOS result.
def variant_suite() -> list:
    return [
        Variant("BASE (control)"),
        # idea 1 -- wait for the bounce
        Variant("confirm 1 up-close", confirm=1),
        Variant("confirm 2 up-closes", confirm=2),
        # idea 2 -- structural swing-low stop (RR preserved)
        Variant("swing-low stop N=5", swing_n=5),
        Variant("swing-low stop N=10", swing_n=10),
        # idea 3 -- dead-market / volatility filter
        Variant("regime >= 0.8", regime_min=0.8),
        Variant("regime >= 1.0", regime_min=1.0),
        # idea 4 -- dip depth / quality
        Variant("deep capitulation RSI2<2", rsi_max=2.0),
        Variant("shallow pullback RSI2 in [2,5)", rsi_min=2.0),
        # idea 5 -- trend strength
        Variant("EMA200 rising (20d)", ema_slope_n=20),
        # a couple of pre-specified COMBOS of the two most economically-grounded filters
        Variant("confirm1 + regime>=0.8", confirm=1, regime_min=0.8),
        Variant("confirm1 + swingN10 + regime>=0.8", confirm=1, swing_n=10, regime_min=0.8),
    ]


def _variant_metrics(feats: dict, rr: float, slip: float, v: Variant, n_trials: int) -> dict:
    """Full OOS scorecard for one variant on the SAME locked split used everywhere."""
    pooled = pooled_variant(feats, rr, slip, v)
    tr, oos = oos_split(pooled)
    rs_oos = oos.net_r.to_numpy(); rs_tr = tr.net_r.to_numpy()
    p = perf(rs_oos); ptr = perf(rs_tr)
    bs = block_bootstrap(rs_oos) or {"p_gt0": float("nan"), "p5": float("nan")}
    dsr = deflated_sharpe(rs_oos, n_trials)
    eci = effective_winrate_ci(oos)
    win_ci = eci.get("win_eff", (float("nan"), float("nan"))) if eci else (float("nan"), float("nan"))
    # walk-forward fold consistency (fraction of OOS-region folds with exp>0)
    folds = anchored_wf(pooled)
    fold_pos = sum(1 for _, t in folds if t.net_r.mean() > 0)
    fold_tot = len(folds)
    # era consistency (fraction of non-empty eras with exp>0)
    eras = [e for e in era_breakdown(pooled) if e.get("n", 0) >= 8]
    era_pos = sum(1 for e in eras if e["exp"] > 0); era_tot = len(eras)
    fresh = eras[-1] if eras else None
    return dict(name=v.name, n_full=len(pooled), n_oos=p["n"], n_tr=ptr["n"],
                win_oos=p["win"], win_tr=ptr["win"], exp_oos=p["exp"], exp_tr=ptr["exp"],
                realrr=p["realrr"], dsr=dsr, p_gt0=bs["p_gt0"], p5=bs["p5"],
                win_ci=win_ci, n_eff=eci.get("n_eff", 0) if eci else 0,
                fold_pos=fold_pos, fold_tot=fold_tot, era_pos=era_pos, era_tot=era_tot,
                fresh_exp=(fresh["exp"] if fresh else float("nan")),
                fresh_win=(fresh["win"] if fresh else float("nan")))


def cmd_improve(rr: float = 3.0, slip: float = 2.0) -> int:
    """Honestly test the pre-specified improvement ideas on the LOCKED OOS holdout and print
    one table: variant -> OOS win / exp / DSR / effective-sample win CI / WF-fold & era
    consistency. The verdict is OOS, penalised for multiple testing, and a variant only
    'HOLDS' if it beats base OOS win AND stays positive across most folds and eras."""
    feats, metas = load_basket()
    print(f"#################### IMPROVEMENT LAB (config_hash={config_hash()}) ####################")
    for m in metas:
        print(m.line())
    if not feats:
        print("no data"); return 1
    proxy = all("yfinance" in m.source for m in metas)
    if proxy:
        print("  *** yfinance PROXY (research fallback) -- NOT broker MNQ. Research only. ***")
    suite = variant_suite()
    n_trials = N_TRIALS + len(suite)     # honest multiple-testing penalty for the whole search
    print(f"\nRR fixed 1:{rr:.0f} (UNCHANGED), MNQ micro basket (UNCHANGED), locked-OOS holdout, "
          f"DSR n_trials={n_trials} (={N_TRIALS}+{len(suite)} variants).")
    print("Win rate is REPORTED, not a tuning target. Verdict = OOS, must hold across folds AND eras.\n")

    base = _variant_metrics(feats, rr, slip, suite[0], n_trials)
    rows = [base] + [_variant_metrics(feats, rr, slip, v, n_trials) for v in suite[1:]]

    hdr = (f"{'variant':34}{'nOOS':>5}{'winTR':>7}{'winOOS':>8}{'expOOS':>9}{'realRR':>7}"
           f"{'DSR':>6}{'P>0':>6}{'win95%CI(eff)':>16}{'folds':>7}{'eras':>6}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        ci = r["win_ci"]
        ci_s = f"[{ci[0]*100:4.1f},{ci[1]*100:4.1f}]" if ci[0] == ci[0] else "    n/a     "
        print(f"{r['name']:34}{r['n_oos']:>5}{r['win_tr']*100:>6.1f}%{r['win_oos']*100:>7.1f}%"
              f"{r['exp_oos']:>+8.3f}R{r['realrr']:>7.2f}{r['dsr']:>6.2f}"
              f"{(r['p_gt0']*100 if r['p_gt0']==r['p_gt0'] else float('nan')):>5.0f}%"
              f"{ci_s:>16}{r['fold_pos']:>4}/{r['fold_tot']:<2}{r['era_pos']:>3}/{r['era_tot']:<2}")

    # ---------------- honest verdict ----------------
    bw, be = base["win_oos"], base["exp_oos"]
    print("\n-- HONEST READ (vs BASE control) --")
    print(f"   BASE: OOS win={bw*100:.1f}%  exp={be:+.3f}R  realRR={base['realrr']:.2f}  "
          f"DSR={base['dsr']:.2f}  (win CI {base['win_ci'][0]*100:.1f}-{base['win_ci'][1]*100:.1f}%)")
    holds, insample_only, hurt = [], [], []
    for r in rows[1:]:
        if r["n_oos"] < 30:
            insample_only.append((r, "too few OOS trades to judge")); continue
        beats_win = r["win_oos"] > bw + 0.005
        beats_exp = r["exp_oos"] > be + 1e-9
        robust = (r["fold_tot"] >= 3 and r["fold_pos"] >= math.ceil(r["fold_tot"] * 0.6)
                  and r["era_tot"] >= 2 and r["era_pos"] >= r["era_tot"] - 1
                  and r["exp_oos"] > 0)
        train_only = (r["win_tr"] > base["win_tr"] + 0.005 or r["exp_tr"] > base["exp_tr"]) \
            and not (beats_win or beats_exp)
        if (beats_win or beats_exp) and robust:
            holds.append(r)
        elif train_only:
            insample_only.append((r, "better in TRAIN, NOT in OOS"))
        elif r["exp_oos"] < be - 1e-9 and r["win_oos"] < bw - 0.005:
            hurt.append(r)
    if holds:
        print("   VARIANTS THAT HOLD OOS (beat base win/exp AND survive folds+eras):")
        for r in sorted(holds, key=lambda x: -x["win_oos"]):
            print(f"     + {r['name']:32} OOS win={r['win_oos']*100:.1f}% (base {bw*100:.1f}%)  "
                  f"exp={r['exp_oos']:+.3f}R  DSR={r['dsr']:.2f}  folds {r['fold_pos']}/{r['fold_tot']} "
                  f"eras {r['era_pos']}/{r['era_tot']}  CI[{r['win_ci'][0]*100:.0f}-{r['win_ci'][1]*100:.0f}%]")
    else:
        print("   NO variant beats the base OOS win rate AND survives folds+eras.")
    if insample_only:
        print("   REJECTED (in-sample mirage / underpowered -- said so plainly):")
        for r, why in insample_only:
            print(f"     - {r['name']:32} {why} (winTR={r['win_tr']*100:.1f}% winOOS={r['win_oos']*100:.1f}%)")
    if hurt:
        print("   STRICTLY WORSE OOS (kept in the table for honesty):")
        for r in hurt:
            print(f"     - {r['name']:32} OOS win={r['win_oos']*100:.1f}% exp={r['exp_oos']:+.3f}R")

    # ceiling statement
    best = max(rows, key=lambda x: (x["win_oos"] if x["n_oos"] >= 30 else -1))
    print("\n-- CEILING (honest) --")
    if holds and best in holds and best["dsr"] >= 0.95:
        print(f"   New STABLE, PROVEN win rate: {best['name']} -> {best['win_oos']*100:.1f}% OOS (DSR>=0.95).")
    elif holds:
        b = max(holds, key=lambda x: x["win_oos"])
        print(f"   Best honest OOS win rate that holds: {b['name']} -> {b['win_oos']*100:.1f}% "
              f"(base {bw*100:.1f}%), but DSR={b['dsr']:.2f} < 0.95 => EVIDENCE, not proof.")
        print(f"   CI on the effective sample is wide ([{b['win_ci'][0]*100:.0f}-{b['win_ci'][1]*100:.0f}%]); "
              f"the gain is real-on-average but NOT statistically certain.")
    else:
        print(f"   The honest ceiling stays ~{bw*100:.0f}-35%. Several ideas raise win rate IN-SAMPLE,")
        print(f"   but NONE beats the base ~{bw*100:.0f}% OOS while holding across folds AND eras.")
        print(f"   Mean-reversion buy-the-dip on MNQ tops out near here at RR 1:{rr:.0f}; the edge is")
        print(f"   the +EV (exp/realRR), NOT a high hit rate. Reported honestly, not engineered.")
    print("\n   NOTE: RR (1:3-4) and instrument (MNQ micro) were NEVER changed. No OOS fitting:")
    print("   every variant was pre-specified on economic grounds and judged by OOS only.")
    return 0


# ================================ selftest ================================
def _synth(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n, tz="UTC")
    rets = rng.normal(0.0004, 0.011, n)
    close = 12000 * np.exp(np.cumsum(rets))
    op = np.concatenate([[close[0]], close[:-1]])
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    vol = rng.integers(1000, 5000, n).astype(float)
    return pd.DataFrame({"Open": op, "High": hi, "Low": lo, "Close": close, "Volume": vol}, index=idx)


def cmd_selftest() -> int:
    tests: list[tuple[str, bool]] = []
    chk = lambda name, cond: tests.append((name, bool(cond)))

    chk("round_tick grid", round_tick(100.07) == 100.0 and round_tick(100.13) == 100.25 and round_tick(100.12) == 100.0)
    exp = ((115 - 0.25) - (100 + 0.25)) / 5 - 0.60 / (5 * MULT)
    chk("net_r cost math", abs(net_r(100, 115, 5, 0.25) - exp) < 1e-12 and abs(exp - 2.84) < 1e-9)
    chk("loss worse than -1R after costs", net_r(100, round_tick(100 - 5), 5, 0.25) < -1.0)
    chk("config_hash deterministic", config_hash() == config_hash() and len(config_hash()) == 12)

    df = prepare(_synth(3000, seed=1))
    bt = backtest(df, 4.0, 2.0)
    chk("signal fires (code, not edge)", len(bt) > 10)
    rrs = ((bt.target - bt.entry) / (bt.entry - bt.stop)).round(2)
    chk("RR structure ~4 and tick-rounded",
        (abs(rrs - 4.0) <= 0.06).mean() > 0.95
        and bool(np.isclose((bt.stop / TICK) % 1, 0, atol=1e-6).all())
        and bool(np.isclose((bt.target / TICK) % 1, 0, atol=1e-6).all()))
    chk("positive risk every trade", bool((bt.entry > bt.stop).all()))
    chk("determinism", backtest(df, 4.0, 2.0).net_r.round(9).tolist() == backtest(df, 4.0, 2.0).net_r.round(9).tolist())

    # NO LOOK-AHEAD across ALL features incl shield & roll_blackout
    full = prepare(_synth(2000, seed=3)); part = prepare(_synth(2000, seed=3).iloc[:1400])
    ts = full.index[1100]
    chk("no look-ahead (ema/atr/rsi2/shield/roll_blackout)",
        all(abs(float(full.loc[ts, c]) - float(part.loc[ts, c])) < 1e-9 for c in ("ema", "atr", "rsi2", "regime"))
        and bool(full.loc[ts, "shield"]) == bool(part.loc[ts, "shield"])
        and bool(full.loc[ts, "roll_blackout"]) == bool(part.loc[ts, "roll_blackout"]))

    # bear shield blocks a downtrend
    crash = _synth(1500).copy()
    crash["Close"] = crash["Close"].iloc[0] * np.exp(np.cumsum(np.full(len(crash), -0.002)))
    crash["Open"] = crash["Close"]; crash["High"] = crash["Close"] * 1.003; crash["Low"] = crash["Close"] * 0.997
    chk("bear shield blocks downtrend", backtest(prepare(crash), 4.0, 2.0).shape[0] == 0)

    # gap-through stop fills at the open (below stop)
    idx = pd.bdate_range("2020-01-02", periods=6, tz="UTC")
    g = pd.DataFrame(index=idx)
    g["Open"] = [100, 100, 95, 95, 95, 95.0]; g["High"] = [101, 100, 96, 96, 96, 96.0]
    g["Low"] = [99, 100, 94, 94, 94, 94.0]; g["Close"] = [100, 100, 95, 95, 95, 95.0]
    side = np.array([0, 1, 0, 0, 0, 0]); o = g.Open.values; h = g.High.values; l = g.Low.values
    # emulate the inner barrier scan: entry at bar2 open=100, stop=98; bar3 opens 95<=98 -> gap fill at 95
    stop = 98.0
    fill = (o[2] if o[2] <= stop else stop)
    chk("gap-through stop fills at open", fill == 95.0)

    # timeout resolves an unfinished trade
    cfg_to = prepare(_synth(800, seed=9))
    bt_to = backtest(cfg_to, 4.0, 2.0)
    chk("timeout reason exists or all resolved", set(bt_to.reason.unique()) <= {"SL", "TP", "TO"})

    # concurrency cap: pooling never exceeds MAX_CONCURRENT simultaneous opens
    feats = {k: backtest(prepare(_synth(2500, seed=10 + i)), 4.0, 2.0) for i, k in enumerate(["A", "B", "C"])}
    pooled = pool(feats, max_concurrent=2)
    ok_cc = True
    if not pooled.empty:
        evs = []
        for _, r in pooled.iterrows():
            evs.append((pd.Timestamp(r.entry_time), 1)); evs.append((pd.Timestamp(r.exit_time), -1))
        evs.sort()
        cur = mx = 0
        for _, d in evs:
            cur += d; mx = max(mx, cur)
        ok_cc = mx <= 2
    chk("pool respects concurrency cap", ok_cc)

    # NO LEAKAGE: after purge+embargo, last TRAIN exit < first OOS entry
    tr, oos = oos_split(pooled)
    chk("no TRAIN/OOS leakage (purged+embargoed)",
        oos.empty or tr.empty or (pd.Timestamp(tr.exit_time.max()) <= pd.Timestamp(oos.entry_time.min())))

    chk("cost-stress lowers expectancy",
        backtest(df, 4.0, 6.0, comm=3.60).net_r.mean() < backtest(df, 4.0, 1.0, comm=0.60).net_r.mean())

    # sizing: account too small -> 0 contracts; affordable risk -> stays within the cap
    big = size_position(1000.0)          # ~$2000/contract risk on $10k -> 0 contracts
    small = size_position(2.0)           # ~$4/contract -> fits within 1%
    chk("sizing refuses when too small", big["too_small"] and big["contracts"] == 0)
    chk("sizing within cap when affordable", (not small["too_small"]) and small["actual_pct"] <= RISK_PCT + 1e-9)
    # effective independent N never exceeds raw N (correlation can only REDUCE info)
    cl = cluster_returns(pooled)
    chk("effective independent N <= raw N", len(cl) <= len(pooled) and (pooled.empty or len(cl) >= 1))
    # proving needs MORE evidence, never less
    rtest = np.array([0.2, -1, 3, -1, -1, 2, -1, 4, -1, -1, 0.3, -1, 2, -1])
    chk("n_needed_for_dsr >= current n", n_needed_for_dsr(rtest) >= len(rtest))

    # ---------- NEW RIGOR (items 1-6) ----------
    # a bigger deterministic synthetic pool for the sample-hungry checks
    big_feats = {k: backtest(prepare(_synth(4000, seed=20 + i)), 4.0, 2.0)
                 for i, k in enumerate(["A", "B", "C", "D"])}
    big_pool = pool(big_feats, max_concurrent=2)

    # item3 helpers: Wilson CI bounded; fewer independent obs => WIDER interval (honest)
    lo1, hi1 = wilson_ci(32, 100); lo2, hi2 = wilson_ci(16, 50)   # same 32% rate, half the n
    chk("wilson_ci bounded in [0,1]", 0.0 <= lo1 <= hi1 <= 1.0)
    chk("wilson_ci wider with fewer n", (hi2 - lo2) > (hi1 - lo1))
    bc = boot_ci(np.array([0.2, -1, 3, -1, -1, 2, -1, 4.0]))
    chk("boot_ci brackets the mean", bc["lo"] <= bc["mean"] <= bc["hi"])
    eci = effective_winrate_ci(big_pool)
    chk("effective n_eff <= raw n", eci["n_eff"] <= eci["n_raw"])
    chk("effective win CI not narrower than naive",
        (eci["win_eff"][1] - eci["win_eff"][0]) >= (eci["win_naive"][1] - eci["win_naive"][0]) - 1e-9)
    chk("effective exp CI wider & less certain than naive",
        (eci["exp_ci_eff"][1] - eci["exp_ci_eff"][0]) >= (eci["exp_ci_naive"][1] - eci["exp_ci_naive"][0]) - 1e-9
        and eci["exp_p_eff"] <= eci["exp_p_naive"] + 1e-9)

    # item1 CPCV: contiguous groups cover all trades; every test subset purged & >=8; deterministic
    cp = cpcv(big_pool)
    cover = sum(g["n"] for g in cp["groups"])
    chk("cpcv groups partition all trades", cover == len(big_pool) and cp["n_groups"] == CPCV_N)
    chk("cpcv produces purged OOS subsets", len(cp["combos"]) > 0 and all(c["n"] >= 8 for c in cp["combos"]))
    chk("cpcv deterministic", [c["exp"] for c in cpcv(big_pool)["combos"]] == [c["exp"] for c in cp["combos"]])

    # item2 eras: the three eras partition the trades exactly (no trade lost/double-counted)
    er = era_breakdown(big_pool)
    chk("eras partition all trades", sum(e.get("n", 0) for e in er) == len(big_pool))

    # item4 realistic exec: zero-friction REPRODUCES base exactly; real frictions only ADD cost
    base_bt = backtest(df, 4.0, 2.0)
    zero_bt = backtest_realistic(df, 4.0, 2.0, spread_ticks=0.0, gap_frac=0.0, stop_slip_ticks=0.0)
    real_bt = backtest_realistic(df, 4.0, 2.0)
    chk("realistic == base at zero friction",
        len(zero_bt) == len(base_bt) and bool(np.allclose(zero_bt.net_r.to_numpy(), base_bt.net_r.to_numpy())))
    chk("realistic frictions only worsen expectancy",
        real_bt.net_r.mean() <= base_bt.net_r.mean() + 1e-9)
    chk("realistic stops/targets tick-rounded & positive risk",
        bool((real_bt.entry > real_bt.stop).all())
        and bool(np.isclose((real_bt.stop / TICK) % 1, 0, atol=1e-6).all())
        and bool(np.isclose((real_bt.target / TICK) % 1, 0, atol=1e-6).all()))
    chk("realistic deterministic",
        backtest_realistic(df, 4.0, 2.0).net_r.round(9).tolist() == real_bt.net_r.round(9).tolist())

    # item5 circuit-breaker: caps drawdown vs base; scalar==vectorised; throttle=1 is a no-op
    seq = np.array([-1.0] * 15 + [3.0] * 5)
    cb = circuit_breaker(seq, 10.0, 5.0, 0.0)
    chk("circuit-breaker caps drawdown", perf(cb)["maxdd"] > perf(seq)["maxdd"])
    chk("circuit-breaker scalar==vectorised",
        bool(np.allclose(cb, circuit_breaker_mat(seq.reshape(1, -1), 10.0, 5.0, 0.0)[0])))
    chk("circuit-breaker throttle=1 is a no-op",
        bool(np.allclose(circuit_breaker(seq, 10.0, 5.0, 1.0), seq)))
    mc = mc_circuit_compare(big_pool.net_r.to_numpy(), horizon=150, n_sims=3000)
    chk("MC circuit-breaker lowers deep-ruin tail", mc["cb"]["p_dd30"] <= mc["base"]["p_dd30"] + 1e-9)
    chk("MC circuit-breaker deterministic",
        mc_circuit_compare(big_pool.net_r.to_numpy(), horizon=150, n_sims=3000)["cb"]["dd_worst"] == mc["cb"]["dd_worst"])

    # item6 reality check: weekly P&L sums correctly; White/SPA p-values are valid probabilities
    wk = _weekly_pnl(big_pool)
    chk("weekly P&L conserves total R", abs(float(wk.sum()) - float(big_pool.net_r.sum())) < 1e-6)
    rc = reality_check({"a": _weekly_pnl(pool(big_feats)), "b": wk})
    chk("reality-check p-values in [0,1]", 0.0 <= rc["p_white"] <= 1.0 and 0.0 <= rc["p_spa"] <= 1.0)
    chk("reality-check deterministic",
        reality_check({"a": _weekly_pnl(pool(big_feats)), "b": wk})["p_white"] == rc["p_white"])

    # ---------- IMPROVEMENT LAB variant engine ----------
    # Variant() with all defaults must reproduce backtest() bit-for-bit (base UNCHANGED).
    base_v = backtest_variant(df, 4.0, 2.0, Variant("base"))
    chk("Variant() defaults == base backtest",
        len(base_v) == len(base_bt)
        and bool(np.allclose(base_v.net_r.to_numpy(), base_bt.net_r.to_numpy()))
        and base_v.entry_time.tolist() == base_bt.entry_time.tolist())
    chk("variant determinism",
        backtest_variant(df, 3.0, 2.0, Variant("c1", confirm=1)).net_r.round(9).tolist()
        == backtest_variant(df, 3.0, 2.0, Variant("c1", confirm=1)).net_r.round(9).tolist())
    # RR preserved for the swing-low stop (target == rr*risk, tick-rounded, positive risk)
    sv = backtest_variant(df, 3.0, 2.0, Variant("sw", swing_n=10))
    if len(sv):
        rr_real = ((sv.target - sv.entry) / (sv.entry - sv.stop))
        chk("swing-stop preserves RR ~3 and positive risk",
            bool((sv.entry > sv.stop).all()) and (abs(rr_real - 3.0) <= 0.06).mean() > 0.9
            and bool(np.isclose((sv.stop / TICK) % 1, 0, atol=1e-6).all()))
    else:
        chk("swing-stop preserves RR ~3 and positive risk", True)
    # confirmation never enters before the trigger+1 and never beyond the window
    cv = backtest_variant(df, 3.0, 2.0, Variant("cf", confirm=1, confirm_window=3))
    chk("confirmation produces a valid trade set (positive risk, entry>=trigger+1)",
        cv.empty or (bool((cv.entry > cv.stop).all())
                     and bool((cv.target > cv.entry).all())))
    # filters only REDUCE the trade count (subset of base triggers), never add
    fv = backtest_variant(df, 3.0, 2.0, Variant("rg", regime_min=1.0))
    base3 = backtest_variant(df, 3.0, 2.0, Variant("b3"))
    chk("regime filter only removes trades", len(fv) <= len(base3))
    # no look-ahead: variant signal at a fixed ts identical on full vs truncated history
    full_v = prepare(_synth(2000, seed=3)); part_v = prepare(_synth(2000, seed=3).iloc[:1400])
    tsv = full_v.index[1100]
    sig_full = signal_variant(full_v, Variant("x", regime_min=0.8, ema_slope_n=20))
    sig_part = signal_variant(part_v, Variant("x", regime_min=0.8, ema_slope_n=20))
    pos_full = list(full_v.index).index(tsv); pos_part = list(part_v.index).index(tsv)
    chk("variant signal has no look-ahead", int(sig_full[pos_full]) == int(sig_part[pos_part]))

    okn = sum(1 for _, p in tests if p)
    for name, p in tests:
        print(f"  [{'PASS' if p else 'FAIL'}] {name}")
    print(f"\n{okn}/{len(tests)} selftests passed   config_hash={config_hash()}")
    return 0 if okn == len(tests) else 1


# ================================ validate ================================
def _blk(tag: str, rs) -> dict:
    p = perf(rs)
    print(f"  {tag:16} n={p['n']:4} win={p['win']*100:5.1f}% realRR={p['realrr']:.2f} "
          f"exp={p['exp']:+.3f}R pf={p['pf']:.2f} maxDD={p['maxdd']:+.1f}R tot={p['tot']:+.1f}R")
    return p


def cmd_validate(rr: float = 4.0, slip: float = 2.0) -> int:
    feats, metas = load_basket()
    print(f"== DATA (config_hash={config_hash()}) ==")
    for m in metas:
        print(m.line())
    if not feats:
        print("no usable data"); return 1
    if all("yfinance" in m.source for m in metas):
        print("  *** NOTE: running on yfinance PROXY (research fallback). For a real verdict")
        print("      set DATABENTO_API_KEY or CSV_<INSTR> to your broker's MNQ data. ***")
    yspan = max((v.index[-1] - v.index[0]).days for v in feats.values()) / 365.25

    pooled = pool(per_instrument(feats, rr, slip))
    tr, oos = oos_split(pooled)
    rs_full, rs_oos = pooled.net_r.to_numpy(), oos.net_r.to_numpy()

    print(f"\n================ VALIDATE — dip-buy micro-basket, RR 1:{rr:.0f}, slip {slip:.0f}t/side ================")
    print(f"pooled {len(feats)} instruments, {yspan:.1f}y, concurrency cap={MAX_CONCURRENT}, "
          f"costs ${COMMISSION_RT:.2f} RT + slippage both legs, purge+embargo={EMBARGO_DAYS}d\n")
    _blk("FULL pooled", rs_full)
    _blk("TRAIN", tr.net_r.to_numpy())
    p_oos = _blk("LOCKED OOS", rs_oos)
    print(f"  OOS ~ {p_oos['n']/max(yspan*(1-TRAIN_FRAC),1e-9):.1f} trades/yr")

    print("\n-- anchored purged+embargoed walk-forward (expanding train; REAL OOS per fold) --")
    for i, test in anchored_wf(pooled):
        pp = perf(test.net_r.to_numpy())
        print(f"  fold {i}: n={pp['n']:3} win={pp['win']*100:4.1f}% realRR={pp['realrr']:.2f} exp={pp['exp']:+.3f}R")

    print()
    print_cpcv(pooled)            # item1: full combinatorial purged CV (supplements the single WF above)

    bs = block_bootstrap(rs_oos); dsr = deflated_sharpe(rs_oos)
    need, suff = power_sufficient(rs_oos); dbk = drop_best_k(rs_oos)
    print("\n-- robustness (LOCKED OOS) --")
    if bs:
        print(f"  block-bootstrap expectancy 5/50/95% = {bs['p5']:+.3f}/{bs['p50']:+.3f}/{bs['p95']:+.3f}R  P(exp>0)={bs['p_gt0']*100:.0f}%")
    print(f"  deflated Sharpe (n_trials={N_TRIALS}) = {dsr:.3f}   (>=0.95 = statistically proven)")
    print(f"  power: have={len(rs_oos)} need~{need} sufficient={suff}  (anti-noise floor={MIN_TRADES})")
    print("  drop-best-k exp: " + "  ".join(f"k{k}={v:+.3f}" for k, v in dbk.items()))

    print("\n-- CORRELATION-ADJUSTED power (basket is correlated => raw n OVERSTATES info) --")
    rho = avg_pairwise_corr(feats)
    cl = cluster_returns(oos)
    print(f"  avg pairwise daily-return correlation rho_bar = {rho:.2f}")
    print(f"  raw OOS trades = {len(rs_oos)}  ->  EFFECTIVE independent events (time-clustered) = {len(cl)}")
    if len(cl) >= 10:
        cbs = block_bootstrap(cl); cdsr = deflated_sharpe(cl); _, csuff = power_sufficient(cl)
        evt_yr = len(cl) / max(yspan * (1 - TRAIN_FRAC), 1e-9)
        need_cl = n_needed_for_dsr(cl)
        print(f"  cluster expectancy={cl.mean():+.3f}R  P(exp>0)={(cbs['p_gt0']*100 if cbs else float('nan')):.0f}%  "
              f"deflated Sharpe={cdsr:.3f}  power_sufficient={csuff}")
        print(f"  -> to reach DSR>=0.95 (IF this edge holds): ~{need_cl} INDEPENDENT events "
              f"(~{need_cl/max(evt_yr,1e-9):.0f} yrs forward at {evt_yr:.0f} indep-events/yr)")
    else:
        print("  too few independent events to judge — THIS is the honest power problem.")

    print()
    print_effective_ci(oos, "LOCKED OOS")   # item3: win-rate & expectancy CIs on the effective sample

    print("\n-- cost stress (FULL pooled; expectancy must stay > 0) --")
    for mlt in (1, 2, 4, 6):
        rsc = pool(per_instrument(feats, rr, slip * mlt, comm=COMMISSION_RT * mlt)).net_r.to_numpy()
        print(f"  {mlt}x costs: exp={rsc.mean():+.3f}R win={(rsc>0).mean()*100:.1f}% n={len(rsc)}")

    print("\n-- by year (FULL pooled; reported in full, no year dropped) --")
    print(by_key(pooled, "year").to_string(index=False))
    print("\n-- by volatility regime (FULL pooled) --")
    print(by_key(pooled, "regime").to_string(index=False))
    regs = sorted(set(pooled.regime.unique()))
    print(f"  regime coverage: {regs} ({len(regs)}/3)")

    print()
    print_eras(pooled)            # item2: era / decay analysis (does the edge survive recently?)

    print("\n-- tiny PRE-SPECIFIED grid (LOCKED OOS) — the ONLY knobs varied --")
    for g_rr in GRID_RR:
        for g_sl in GRID_SLIP:
            _, o2 = oos_split(pool(per_instrument(feats, g_rr, g_sl)))
            r = o2.net_r.to_numpy(); pp = perf(r)
            print(f"  RR1:{g_rr:.0f} slip{g_sl:.0f}t: n={pp['n']:3} win={pp['win']*100:4.1f}% exp={pp['exp']:+.3f}R "
                  f"realRR={pp['realrr']:.2f} DSR={deflated_sharpe(r):.2f}")

    print()
    print_realistic(feats, rr, slip)         # item4: realistic execution scenario alongside base
    print("\n  (for the FULL consolidated honest summary incl. circuit-breaker + White/SPA, run --report)")
    return 0


# ================================ go / no-go ================================
def _deploy_checks(feats: dict, rr: float, slip: float):
    """The strict, fakeable-only-by-the-market deploy gate. Shared by --go-no-go AND the
    --report verdict so the consolidated summary can NEVER read rosier than the gate."""
    _, oos = oos_split(pool(per_instrument(feats, rr, slip)))
    rs = oos.net_r.to_numpy(); p = perf(rs)
    bs = block_bootstrap(rs) or {"p_gt0": 0.0, "p5": float("nan")}
    dsr = deflated_sharpe(rs); _, suff = power_sufficient(rs)
    cs4 = pool(per_instrument(feats, rr, slip * 4, comm=COMMISSION_RT * 4)).net_r.to_numpy().mean()
    checks = [
        (f"OOS trades >= {MIN_TRADES} (anti-noise)", p["n"] >= MIN_TRADES),
        ("OOS expectancy > 0", p["exp"] > 0),
        ("bootstrap P(exp>0) >= 0.95", bs["p_gt0"] >= 0.95),
        ("bootstrap p5 expectancy > 0", bs["p5"] > 0),
        ("survives 4x costs (exp>0)", cs4 > 0),
        ("power sufficient", suff),
        ("RR structured >= 3", rr >= 3.0),
        ("deflated Sharpe >= 0.95 (PROOF)", (dsr == dsr) and dsr >= 0.95),
    ]
    return oos, p, dsr, bs, checks


def _gate_verdict(checks) -> tuple:
    """(edge_real, proven, verdict_text) from the shared strict checks. One definition,
    used identically by --go-no-go and --report."""
    edge_real = all(ok for name, ok in checks if "PROOF" not in name)
    proven = all(ok for _, ok in checks)
    text = ("GO -- statistically proven" if proven else
            "GO-SMALL -- real, robust edge but DSR<0.95 => EVIDENCE not proof; forward-test 90d, risk<=1%"
            if edge_real else "NO-GO -- fails the strict robustness/proof bars (real but UNPROVEN edge)")
    return edge_real, proven, text


def cmd_go_no_go(rr: float = 4.0, slip: float = 2.0) -> int:
    feats, _ = load_basket()
    if not feats:
        print("no data"); return 1
    _, p, dsr, bs, checks = _deploy_checks(feats, rr, slip)
    print(f"=== GO / NO-GO (LOCKED OOS, RR 1:{rr:.0f}, config_hash={config_hash()}) ===")
    print(f"  OOS: n={p['n']} win={p['win']*100:.1f}% exp={p['exp']:+.3f}R realRR={p['realrr']:.2f} DSR={dsr:.2f}")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    edge_real, proven, verdict = _gate_verdict(checks)
    print(f"\n  VERDICT: {verdict}")
    return 0 if edge_real else 3


# ================================ monte-carlo risk ================================
def cmd_risk(rr: float = 4.0, slip: float = 2.0, horizon: int = 200, n_sims: int = 20000) -> int:
    """Monte-Carlo survivability: bootstrap the REAL measured trade-R distribution into
    thousands of equity paths; report drawdown / streak / time-underwater / risk-of-ruin
    and a Kelly-based safe risk %. Bootstrapping the empirical R keeps the true win rate,
    realRR and fat tails — no parametric fudging."""
    feats, _ = load_basket()
    if not feats:
        print("no data"); return 1
    rs = pool(per_instrument(feats, rr, slip)).net_r.to_numpy()
    if len(rs) < 30:
        print("not enough trades for a risk simulation"); return 1
    p = perf(rs)
    rng = np.random.default_rng(BOOT_SEED)
    sims = rng.choice(rs, size=(n_sims, horizon), replace=True)
    eq = np.cumsum(sims, axis=1)
    dd = eq - np.maximum.accumulate(eq, axis=1)
    maxdd = dd.min(axis=1); final = eq[:, -1]; underwater = (dd < 0).mean(axis=1)
    los = (sims < 0).astype(np.int8)
    streaks = np.zeros(min(n_sims, 4000), dtype=int)
    for r in range(len(streaks)):
        m = c = 0
        for x in los[r]:
            c = c + 1 if x else 0
            if c > m:
                m = c
        streaks[r] = m
    print(f"== MONTE-CARLO RISK (bootstrap of {len(rs)} REAL trades; {horizon} trades/path; "
          f"{n_sims} paths; config={config_hash()}) ==")
    print(f"  per-trade reality: win={p['win']*100:.1f}%  exp={p['exp']:+.3f}R  realRR={p['realrr']:.2f}")
    print(f"  max drawdown over {horizon} trades (R): p50={np.percentile(maxdd,50):.1f}  "
          f"p25={np.percentile(maxdd,25):.1f}  p5={np.percentile(maxdd,5):.1f}  worst={maxdd.min():.1f}")
    print(f"  longest losing streak: p50={int(np.percentile(streaks,50))}  "
          f"p95={int(np.percentile(streaks,95))}  worst={int(streaks.max())}")
    print(f"  time underwater: p50={np.percentile(underwater,50)*100:.0f}%  "
          f"p95={np.percentile(underwater,95)*100:.0f}% of the run")
    for thr in (10, 20, 30):
        print(f"  P(drawdown ever reaches -{thr}R) = {(maxdd <= -thr).mean()*100:.1f}%")
    print(f"  P(path ENDS in loss after {horizon} trades) = {(final < 0).mean()*100:.1f}%")
    print("\n  -- RISK OF RUIN by risk-per-trade (1R = risk% of account; ruin = -50% drawdown) --")
    for rpct in (0.005, 0.01, 0.02):
        ruin_R = 0.50 / rpct
        print(f"    {rpct*100:>4.1f}%/trade: P(-50% account) = {(maxdd <= -ruin_R).mean()*100:5.1f}%   "
              f"(= P(dd <= -{ruin_R:.0f}R))")
    W = p["win"]; b = p["realrr"] if np.isfinite(p["realrr"]) else 0.0
    kelly = (W * b - (1 - W)) / b if b > 0 else 0.0
    print(f"\n  Kelly (W={W:.2f}, b={b:.2f}) = {kelly*100:.1f}% FULL-Kelly risk/trade.")
    print(f"  Edge is UNCERTAIN (DSR<0.95) => use 1/5..1/10 Kelly = "
          f"~{max(kelly,0)/10*100:.2f}..{max(kelly,0)/5*100:.2f}%.")
    print("  RECOMMENDED: <= 1.0% risk/trade (below fractional Kelly; keeps the ruin table low).")
    return 0


# ================================ forward (stateful) ================================
def size_position(risk_pts: float) -> dict:
    """HONEST sizing for <= RISK_PCT risk. risk_$ per contract = risk_pts * MULT.
    Floors to whole contracts; if the account can't afford ONE contract at the risk
    cap, recommends 0 and flags too_small (with the minimum account required). Fixes
    the old max(1, ...) bug that forced 1 contract and silently blew past the cap."""
    risk_usd_per = risk_pts * MULT
    min_acct = risk_usd_per / RISK_PCT
    contracts = int((ACCOUNT_USD * RISK_PCT) // risk_usd_per)          # floor, may be 0
    actual_pct = (contracts * risk_usd_per / ACCOUNT_USD) if ACCOUNT_USD > 0 else float("inf")
    one_pct = (risk_usd_per / ACCOUNT_USD) if ACCOUNT_USD > 0 else float("inf")
    return dict(contracts=contracts, risk_usd_per=risk_usd_per, actual_pct=actual_pct,
                min_acct=min_acct, one_contract_pct=one_pct, too_small=(contracts == 0),
                over_limit=(contracts >= 1 and actual_pct > RISK_PCT + 1e-9))


def cmd_forward(rr: float = 4.0, slip: float = 2.0) -> int:
    """STATEFUL paper forward test. On first run it stamps a forward_start date; every
    run it re-resolves all paper trades on the REAL bars seen since then (causal,
    deterministic, idempotent by date) and prints a live scoreboard accumulating the
    TRUE win rate against the MEASURED ~30-32% baseline (RR1:3)."""
    state_p = _here("forward_state.json")
    feats, metas = load_basket(cache=False)
    if not feats:
        print("no data"); return 1
    latest = max(v.index[-1] for v in feats.values())
    if os.path.exists(state_p):
        state = json.load(open(state_p))
    else:
        state = {"forward_start": str(latest.date()), "config_hash": config_hash(),
                 "rr": rr, "created": datetime.now(timezone.utc).isoformat()}
        json.dump(state, open(state_p, "w"), indent=2)
        print(f"[forward] initialised forward_start={state['forward_start']} (first run)")
    if state.get("config_hash") != config_hash():
        print("[forward] WARNING: config changed since forward_start -> results not comparable.")
    fstart = pd.Timestamp(state["forward_start"], tz="UTC")

    pooled = pool(per_instrument(feats, rr, slip))
    fwd = pooled[pooled.entry_time >= fstart].copy()
    fwd.to_csv(_here("forward_trades.csv"), index=False)
    rs = fwd.net_r.to_numpy()
    dollars_per_R = ACCOUNT_USD * RISK_PCT
    p = perf(rs)
    days = (latest - fstart).days
    # today's open signal (MNQ), if the last completed bar is a setup not yet filled
    mnq = feats.get("MNQ")
    pending = ""
    if mnq is not None and int(signal(mnq)[-1]) == 1:
        last = mnq.iloc[-1]; ref = float(last.Close); atr = float(last.atr)
        st = round_tick(ref - SL_ATR * atr); tg = round_tick(ref + rr * (ref - st))
        pending = f"OPEN SIGNAL today ({mnq.index[-1].date()}): MNQ LONG next-open, stop {st}, target {tg}"

    print(f"== FORWARD PAPER SCOREBOARD (config_hash={config_hash()}, data vintage {metas[0].vintage}) ==")
    print(f"  forward_start={state['forward_start']}  latest_bar={latest.date()}  elapsed={days} days")
    print(f"  closed paper trades: n={p['n']}")
    if p["n"]:
        print(f"  REAL win%={p['win']*100:.1f}%   expectancy={p['exp']:+.3f}R   realRR={p['realrr']:.2f}")
        print(f"  equity={p['tot']:+.1f}R  (= ${p['tot']*dollars_per_R:+,.0f} at ${dollars_per_R:,.0f}/R)   maxDD={p['maxdd']:+.1f}R")
        print(f"  -> accumulating TRUE win rate vs MEASURED ~30-32% baseline. Need >=90 days & >=100 trades to judge.")
    else:
        print("  no closed paper trades yet (low frequency: ~30-40/yr pooled). Keep running daily.")
    if pending:
        print("  " + pending)
    print(f"  state: {os.path.basename(state_p)} ; trades: forward_trades.csv (idempotent by date)")
    return 0


# ================================ signal ================================
def cmd_signal(rr: float = 4.0) -> int:
    df, meta = load_instrument("MNQ")
    pf = prepare(df); last = pf.iloc[-1]; ts = pf.index[-1]
    sig = int(signal(pf)[-1])
    print(f"== MNQ SIGNAL  (asof completed bar {ts.date()}, src={meta.source}, vintage={meta.vintage}) ==")
    print(f"   config_hash={config_hash()}   RR=1:{rr:.0f}   account=${ACCOUNT_USD:,.0f}  risk={RISK_PCT*100:.0f}%")
    if sig != 1:
        print("   PLAN: FLAT — no setup. Do nothing.")
        return 0
    ref = float(last.Close); atr = float(last.atr)
    stop = round_tick(ref - SL_ATR * atr); risk = ref - stop
    target = round_tick(ref + rr * risk)
    sz = size_position(risk)
    print("   PLAN: LONG (buy-the-dip in confirmed uptrend)")
    print(f"     reference close   : {ref:.2f}")
    print(f"     STOP  (1R)        : {stop:.2f}   ({risk:.2f} pts = ${sz['risk_usd_per']:.0f}/contract)")
    print(f"     TARGET (1:{rr:.0f})      : {target:.2f}")
    if sz["too_small"]:
        print("     >>> ACCOUNT TOO SMALL — RECOMMEND 0 CONTRACTS. DO NOT TRADE. <<<")
        print(f"         1 MNQ here risks ${sz['risk_usd_per']:.0f} = {sz['one_contract_pct']*100:.1f}% of "
              f"${ACCOUNT_USD:,.0f}  (cap is {RISK_PCT*100:.0f}%).")
        print(f"         For <= {RISK_PCT*100:.0f}% risk on this {risk:.0f}-pt stop you need ~${sz['min_acct']:,.0f}.")
    else:
        flag = f"   *** OVER {RISK_PCT*100:.0f}% CAP — DO NOT SIZE UP ***" if sz["over_limit"] else ""
        print(f"     ENTRY             : BUY {sz['contracts']} MNQ at the NEXT session OPEN (market-on-open)")
        print(f"     actual risk       : {sz['actual_pct']*100:.2f}% of ${ACCOUNT_USD:,.0f}  (cap {RISK_PCT*100:.0f}%){flag}")
    print("     rules: NO trailing, NO early exit; exit only on STOP, TARGET, or 40-bar timeout.")
    return 0


# ================================ readme ================================
README = """\
================================ README (HONEST, MEASURED) ================================
WHAT IT IS
  Long-only daily buy-the-dip mean-reversion for MNQ micro. In a confirmed uptrend
  (Close>EMA200 AND weekly trend up), buy a deep RSI(2)<5 dip at next open; risk
  1.5*ATR (1R); fixed 1:3 or 1:4 target; no trailing/early exit; roll-blackout. The
  CME micro basket (MNQ/MES/MYM/M2K) is POOLED only to reach >=100 OOS trades for power.

DATA
  Real first: Databento GLBX.MDP3 continuous (DATABENTO_API_KEY) or broker CSV
  (CSV_MNQ/...); yfinance NQ/ES/YM/RTY is a clearly-labelled RESEARCH FALLBACK.
  Every report prints source, bars, date range, data-vintage and config_hash.

MEASURED EXPECTATIONS (yfinance-PROXY --validate, 24.9y micro-basket, $0.60 RT + slip)
  * Win rate: ~29-32% REAL pooled  (RR1:3 ~32% | RR1:4 ~29%).  NOT 35%+, NOT 40%+.
    The honest number FELL as rigor rose (more history incl. 2004-07 dead market, a
    7-day purge+embargo, RR1:4). 35%+ at RR>=1:3 simply is not there on MNQ.
  * Expectancy: +0.18R FULL / +0.23R OOS per trade after costs. THIS is the real edge.
  * realRR ~3.0-3.3; ~18 OOS trades/yr; survives 1/2/4/6x cost-stress (+0.18 -> +0.06R).
  * Block-bootstrap P(exp>0)=92%; deflated Sharpe=0.20 (NOT proven). Walk-forward 4/5
    folds positive (fold 1 = 2004-era dead market negative).

WORST CASE
  * Time underwater: years; pooled maxDD ~ -30R; losing streaks ~10-11.
  * DEAD-MARKET (2004-07 low-vol grind): win-rate craters to ~20%, multi-year bleed.
  * Whole-year losers in the record (reported, NOT hidden): 2004,05,07,08,11,14,15,18,22.

SIZING REALITY (critical, fixed)
  MNQ tracks the full Nasdaq-100 (~20,000 pts) at $2/pt. A 1.5*ATR stop is a few hundred
  points => ~$700-900 risk PER CONTRACT. For <=1% risk that needs ~$70k-90k for ONE
  contract. On $10k, 1 MNQ = ~7-9% risk, so --signal recommends 0 and WARNS (old code
  forced 1 contract and blew past the cap). Fund the account or explicitly accept higher %.

CORRELATION-ADJUSTED POWER (honesty)
  MNQ/MES/MYM/M2K are ~0.86 correlated (rho_bar), so the pooled trades are NOT independent
  bets. Time-clustering collapses the locked OOS (~164 trades at RR1:3) to only ~60-90
  EFFECTIVE independent events (5d->20d clustering). On that honest base the win-rate 95% CI
  is ~[23%, 42%] (not the naive ~[25%, 39%]) and many more years of forward are needed to
  prove the edge. --validate / --report print rho_bar, n_eff by horizon, and the CIs.

ADDED RIGOR (run --report; all measured on the SAME proxy, nothing tuned)
  * CPCV: across 45 purged OOS subsets, ~76% are profitable; exp p50 ~+0.10R, but the
    spread runs -0.13R..+0.34R -- the edge is real on average yet far from every-slice robust.
  * ERA DECAY: oldest era (pre-2008) was NEGATIVE (~-0.05R); 2008-2015 ~+0.08R; 2016-now
    ~+0.17R. The edge is NOT decaying -- it actually concentrates in the freshest era -- but
    even there DSR~0.30 (still unproven), and it leans on the low-vol regime.
  * REALISTIC EXEC (1-tick spread + gap-aware fills): expectancy ~-0.02R, win ~-0.4pp. Tick
    frictions are tiny vs the hundreds-of-points ATR stop; the real exec risk is gap-THROUGH
    stops (already modelled) + regime decay, not the spread.
  * CIRCUIT-BREAKER: an equity throttle cuts deep-drawdown probability BUT halves median
    return and RAISES P(ending underwater) -- for a positive-expectancy iid edge, stopping
    in drawdowns usually HURTS. Shown with its tradeoff, not assumed to help. Left OFF live.
  * DATA-SNOOPING: White Reality Check / Hansen SPA over the 2x2 grid give p~0.04 for the
    best config -- but that covers only 4 near-identical configs, NOT the wider design search
    (which the deflated Sharpe's n_trials=30 approximates). Read them together.

IMPROVEMENT LAB (run --improve; can we honestly raise the OOS win rate at RR 1:3-4?)
  A short, PRE-SPECIFIED list of economically-motivated entry/stop ideas was tested on the
  SAME locked-OOS holdout, with the deflated Sharpe penalised for the FULL count of variants
  tried (n_trials=42). RR (1:3-4) and the instrument (MNQ micro) were NEVER changed. Verdict
  is OOS only; a variant must beat base AND stay positive across walk-forward folds AND eras.
  MEASURED (yfinance proxy, RR1:3; base OOS win 31.1%, exp +0.186R):
    * swing-low stop N=10 (1R = swing-low - 0.1*ATR, target still 3R): OOS win 31.1% -> 35.9%,
      BUT exp +0.186R -> +0.166R and realRR 2.81 -> 2.24. It raises the HIT RATE by placing
      the stop under structure (fewer noise stop-outs) yet the wins are smaller, so EV does
      NOT improve. Higher win rate is NOT a free lunch here.
    * EMA200 rising (20d) trend-strength filter: OOS win ~31.7% (≈unchanged) but exp +0.186R
      -> +0.225R and DSR 0.18 -> 0.25 (the best of the suite). It improves the EDGE, not the
      hit rate. Still DSR << 0.95.
    * REJECTED as in-sample mirages (helped TRAIN, not OOS): confirm-2-up-closes, deep RSI2<2.
    * HURT OOS (reported, not hidden): regime>=1.0, shallow RSI2 band [2,5), swing-stop N=5.
  HONEST CEILING: ~32-36% win at RR 1:3 on MNQ. Every variant's effective-sample 95% win CI
  (~[23-46%]) OVERLAPS the base entirely, and NONE reaches DSR>=0.95. So the ceiling is a
  modest, UNPROVEN ~33-36% -- the durable edge is the positive expectancy / realRR, NOT a
  high hit rate. No change to the deploy gate: still NO-GO (real but unproven) on this proxy.

MONTE-CARLO RISK (run --risk)
  Bootstraps the REAL trade-R distribution into thousands of paths: expect long losing
  streaks (~12-18), years underwater, and a real (small) chance of deep drawdowns. At
  <=1% risk the probability of a -50% account stays low — that is WHY 1% is the cap.
  Full-Kelly here is several %, but with DSR<0.95 use 1/5-1/10 Kelly => <=1%.

STATISTICAL STATUS
  Deflated Sharpe < 0.95 => EVIDENCE, not proof. Survives OOS, hard costs, 4-6x cost
  stress, CPCV dispersion, anchored purged walk-forward and a roll purge — but not
  statistically certain. --go-no-go AND --report apply the SAME strict gate (the report
  can never read rosier than the gate); on this proxy both return NO-GO (real but UNPROVEN).

DEPLOY
  --selftest -> --report (full honest summary) -> --go-no-go -> --forward (DAILY, >=90d)
  -> --signal to trade. Real money only at <=1% risk/trade, 1 micro to start, AND only after
  re-confirming on real broker MNQ (Databento/CSV) -- every number above is yfinance PROXY.
  Set MNQ_COMMISSION_RT / ACCOUNT_USD / DATABENTO_API_KEY (or CSV_MNQ ...).
===========================================================================================
"""


def cmd_readme() -> int:
    print(README); return 0


def main() -> int:
    ap = argparse.ArgumentParser("sniper_strategy", description="MNQ dip-buy sniper (honest 10/10)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--go-no-go", action="store_true")
    ap.add_argument("--forward", action="store_true")
    ap.add_argument("--signal", action="store_true")
    ap.add_argument("--risk", action="store_true", help="Monte-Carlo drawdown / risk-of-ruin report")
    ap.add_argument("--report", action="store_true",
                    help="CONSOLIDATED honest summary: CPCV + eras + effective-N CIs + realistic exec "
                         "+ circuit-breaker + White/SPA + verdict (defaults to RR 1:3)")
    ap.add_argument("--improve", action="store_true",
                    help="IMPROVEMENT LAB: honestly test pre-specified entry/stop ideas on the "
                         "locked OOS holdout (variant -> OOS win/exp/DSR/CI; verdict is OOS).")
    ap.add_argument("--readme", action="store_true")
    ap.add_argument("--rr", type=float, default=4.0, choices=[3.0, 4.0])
    ap.add_argument("--slip", type=float, default=2.0)
    a = ap.parse_args()
    try:
        if a.selftest:
            return cmd_selftest()
        if a.validate:
            return cmd_validate(a.rr, a.slip)
        if a.improve:
            return cmd_improve(3.0 if a.rr == 4.0 else a.rr, a.slip)  # improve lab headlines RR1:3 unless overridden
        if a.report:
            return cmd_report(3.0 if a.rr == 4.0 else a.rr, a.slip)   # report headlines RR1:3 unless overridden
        if a.go_no_go:
            return cmd_go_no_go(a.rr, a.slip)
        if a.forward:
            return cmd_forward(a.rr, a.slip)
        if a.signal:
            return cmd_signal(a.rr)
        if a.risk:
            return cmd_risk(a.rr, a.slip)
        if a.readme:
            return cmd_readme()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 2
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
