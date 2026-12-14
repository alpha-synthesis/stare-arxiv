"""Market data for STARE round 2: one download, one calendar, one adjustment
convention for every agent family and every baseline.

Convention
  * Yahoo Finance daily bars via yfinance, ``auto_adjust=True``: Open, High,
    Low and Close are all multiplied by the same split-and-dividend factor, so
    open-to-close and close-to-open returns are total-return consistent and an
    order filled at the adjusted open is consistent with a mark at the adjusted
    close.  Volume is left as reported.
  * The unadjusted bars and the corporate actions (dividends, splits) are
    downloaded too, only to document the adjustment (they are not used by the
    environment).
  * Calendar: dates on which all tickers of the universe have a complete,
    positive OHLC bar.  No forward filling.
  * Adjusted price LEVELS depend on the download date (later dividends rescale
    history); returns do not.  The download is cached once and hashed; every
    run reads the cached file.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Fixed 28-asset universe inherited from the submission and filtered by data availability (NOT a point-in-time DJIA):
# against the DJIA on 2019-01-01 it includes BAC (removed from the index on 2013-09-23) and omits VZ, DWDP and WBA;
# RTX is Yahoo's history of UTX.  See the protocol manifest (data.universe_note).
UNIVERSE_28 = ["AAPL", "AXP", "BA", "CAT", "CSCO", "CVX", "DIS", "GS", "HD", "IBM", "INTC", "JNJ",
               "JPM", "KO", "MCD", "MMM", "MRK", "MSFT", "NKE", "PFE", "PG", "RTX", "TRV", "UNH",
               "V", "WMT", "XOM", "BAC"]
FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(tickers: list[str], start: str, end: str, out_dir: Path) -> dict:
    """Download adjusted bars, unadjusted bars and actions; write long CSVs and a manifest."""
    import yfinance as yf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    adj = yf.download(tickers, start=start, end=end, auto_adjust=True, actions=False, progress=False, threads=True)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, actions=True, progress=False, threads=True)

    def to_long(df: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
        parts = []
        for f in fields:
            if f not in df.columns.get_level_values(0):
                continue
            s = df[f].stack(future_stack=True).rename(f)
            parts.append(s)
        out = pd.concat(parts, axis=1).reset_index()
        out.columns = ["date", "ticker"] + list(out.columns[2:])
        return out.sort_values(["date", "ticker"])

    adj_long = to_long(adj, FIELDS)
    raw_long = to_long(raw, ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"])
    p_adj = out_dir / "ohlcv_adjusted.csv"
    p_raw = out_dir / "ohlcv_unadjusted_with_actions.csv"
    adj_long.to_csv(p_adj, index=False)
    raw_long.to_csv(p_raw, index=False)
    manifest = {
        "downloaded_utc": stamp, "source": "Yahoo Finance via yfinance", "yfinance_version": yf.__version__,
        "tickers": tickers, "start": start, "end_exclusive": end,
        "files": {p_adj.name: sha256(p_adj), p_raw.name: sha256(p_raw)},
        "adjustment": "auto_adjust=True (OHLC scaled by split+dividend factor); volume as reported",
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@dataclass
class Market:
    """Wide matrices on the common calendar: index = dates, columns = tickers."""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    source_sha256: str

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def window(self, start: str, end: str) -> "Market":
        sl = slice(pd.Timestamp(start), pd.Timestamp(end))
        return Market(self.open.loc[sl], self.high.loc[sl], self.low.loc[sl], self.close.loc[sl],
                      self.volume.loc[sl], self.source_sha256)


def load_market(path: Path, tickers: list[str] = UNIVERSE_28) -> Market:
    path = Path(path)
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df.ticker.isin(tickers)]
    wide = {f: df.pivot(index="date", columns="ticker", values=f).reindex(columns=tickers).sort_index() for f in FIELDS}
    ok = pd.concat([wide[f].notna().all(axis=1) for f in FIELDS], axis=1).all(axis=1)
    for f in ("Open", "High", "Low", "Close"):
        ok &= (wide[f] > 0).all(axis=1)
    wide = {f: v.loc[ok].astype(float) for f, v in wide.items()}
    m = Market(wide["Open"], wide["High"], wide["Low"], wide["Close"], wide["Volume"], sha256(path))
    v = validate_market(m)
    if v["high_below_max_open_close"] or v["low_above_min_open_close"]:
        raise ValueError(f"inconsistent bars in {path}: {v}")
    return m


def validate_market(m: Market) -> dict:
    """Bar consistency checks (adjusted bars)."""
    o, h, l, c = m.open, m.high, m.low, m.close
    tol = 1e-6
    bad_hi = ((h + tol * h) < np.maximum(o, c)).sum().sum()
    bad_lo = ((l - tol * l) > np.minimum(o, c)).sum().sum()
    r = c.pct_change().iloc[1:]
    return {
        "dates": int(len(m.dates)), "first": str(m.dates[0].date()), "last": str(m.dates[-1].date()),
        "tickers": len(m.tickers), "high_below_max_open_close": int(bad_hi), "low_above_min_open_close": int(bad_lo),
        "max_abs_daily_close_return": float(r.abs().max().max()),
        "argmax_abs_return": f"{r.abs().max().idxmax()} {r.abs().idxmax()[r.abs().max().idxmax()].date()}",
        "weekday_counts": {int(k): int(v) for k, v in pd.Series(m.dates.dayofweek).value_counts().sort_index().items()},
    }


def compare_with_logged_closes(m: Market, logged: pd.DataFrame) -> pd.DataFrame:
    """Old runs logged adjusted closes downloaded in April 2026.  Since then the
    adjustment factor of each ticker can only have changed by a constant
    (later dividends), so close_new / close_old must be constant per ticker."""
    common = logged.index.intersection(m.dates)
    ratio = m.close.loc[common, logged.columns] / logged.loc[common]
    out = pd.DataFrame({"ratio_mean": ratio.mean(), "ratio_rel_sd": ratio.std() / ratio.mean(),
                        "max_abs_daily_return_diff": (m.close.loc[common, logged.columns].pct_change()
                                                      - logged.loc[common].pct_change()).abs().max(),
                        "n_dates": len(common)})
    out["calendar_new_not_in_logged"] = len(m.window(str(common.min().date()), str(common.max().date())).dates.difference(logged.index))
    out["calendar_logged_not_in_new"] = len(logged.index.difference(m.dates))
    return out
