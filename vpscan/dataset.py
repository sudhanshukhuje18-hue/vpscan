"""Build the stock-by-day dataset (features at close of t, labels from t+1 onward)."""
import numpy as np
import pandas as pd

from .features import FEATURES, RANK_SOURCES, market_features, stock_features
from .labels import HORIZONS, market_labels, stock_labels


def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize() if d.index.tz is not None \
        else pd.to_datetime(d.index).normalize()
    d = d[~d.index.duplicated()].sort_index()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["Open", "High", "Low", "Close"])
    d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    d["Volume"] = d["Volume"].fillna(0)
    return d


def build_dataset(prices: dict, index_df: pd.DataFrame, n: int = 100, min_turnover: float = 0.5,
                  min_price: float = 20.0) -> pd.DataFrame:
    """prices: {ticker: OHLCV DataFrame}. Returns one row per (date, symbol) that was liquid at t.
    The most recent date is kept even though its labels are NaN (that's the live signal day)."""
    idx = clean(index_df)
    mkt = market_features(idx).join(market_labels(idx))
    parts = []
    for sym, raw in prices.items():
        try:
            df = clean(raw)
            if len(df) < n + 30:
                continue
            d = stock_features(df, n).join(stock_labels(df))
            d = d.dropna(subset=["pct_vs_poc"])
            d = d[(d["turnover20_cr"] >= min_turnover) & (d["close"] >= min_price)]
            if d.empty:
                continue
            d["symbol"] = sym
            parts.append(d)
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    ds = pd.concat(parts)
    ds.index.name = "date"
    ds = ds.reset_index().merge(mkt.reset_index().rename(columns={mkt.index.name or "index": "date"}),
                                on="date", how="left")
    for c in RANK_SOURCES:                                   # cross-sectional percentile per day
        ds[f"{c}_rk"] = ds.groupby("date")[c].rank(pct=True)
    for k in HORIZONS:
        ds[f"xret_{k}d"] = ds[f"ret_{k}d"] - ds[f"mkt_ret_{k}d"]
    med = ds.groupby("date")["xret_1d"].transform("median")
    ds["y_out"] = (ds["xret_1d"] > med).astype("float32").where(ds["xret_1d"].notna())
    fcols = FEATURES + [f"ret_{k}d" for k in HORIZONS] + [f"xret_{k}d" for k in HORIZONS]
    ds[fcols] = ds[fcols].astype("float32")
    return ds.sort_values(["date", "symbol"]).reset_index(drop=True)
