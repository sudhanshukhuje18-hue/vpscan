"""Per-stock features, computed at the close of day t using only data up to t."""
import numpy as np
import pandas as pd

from .volume_profile import rolling_profile_levels

STOCK_FEATURES = [
    "pct_vs_poc", "pct_vs_vah", "pct_vs_val", "va_width",
    "ret1", "ret5", "ret20", "ret60", "atr14_pct", "dist_52w_high", "above_res20",
    "relvol1", "relvol5", "turnover20_cr", "gap", "range_pct", "close_loc",
    "support_held5", "vol20",
]
MARKET_FEATURES = ["mkt_ret1", "mkt_ret5", "mkt_vol20"]
RANK_SOURCES = ["ret5", "ret20", "relvol5", "pct_vs_poc"]          # cross-sectional percentile ranks
FEATURES = STOCK_FEATURES + MARKET_FEATURES + [f"{c}_rk" for c in RANK_SOURCES]


def stock_features(df: pd.DataFrame, n: int = 100, bin_pct: float = 0.005) -> pd.DataFrame:
    o, h, l, c, v = (df[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    lv = rolling_profile_levels(df, n, bin_pct)
    f = pd.DataFrame(index=df.index)
    f["pct_vs_poc"] = c / lv["poc"] - 1
    f["pct_vs_vah"] = c / lv["vah"] - 1
    f["pct_vs_val"] = c / lv["val"] - 1
    f["va_width"] = (lv["vah"] - lv["val"]) / lv["poc"]
    for k in (1, 5, 20, 60):
        f[f"ret{k}"] = c.pct_change(k)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr14_pct"] = tr.rolling(14).mean() / c
    f["dist_52w_high"] = c / h.rolling(250, min_periods=120).max() - 1
    f["above_res20"] = c / h.shift(1).rolling(20).max() - 1       # >0 means breakout above 20d high
    v20 = v.rolling(20).mean().replace(0, np.nan)
    f["relvol1"] = v / v20
    f["relvol5"] = v.rolling(5).mean() / v20
    f["turnover20_cr"] = (c * v).rolling(20).mean() / 1e7
    f["gap"] = o / c.shift() - 1
    f["range_pct"] = (h - l) / c
    f["close_loc"] = (c - l) / (h - l).replace(0, np.nan)
    held = (c.rolling(5).min() >= lv["poc"] * 0.99).astype(float)
    f["support_held5"] = held.where(lv["poc"].notna())
    f["vol20"] = c.pct_change().rolling(20).std()
    f["close"] = c
    return f


def market_features(index_df: pd.DataFrame) -> pd.DataFrame:
    c = index_df["Close"]
    return pd.DataFrame({"mkt_ret1": c.pct_change(), "mkt_ret5": c.pct_change(5),
                         "mkt_vol20": c.pct_change().rolling(20).std()})
