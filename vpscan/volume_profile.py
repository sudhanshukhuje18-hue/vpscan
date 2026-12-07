"""Causal rolling volume profile (POC / value-area levels) for one stock.

Price bins are fixed-width in log space and anchored at absolute price levels, so the profile at
day t depends ONLY on data up to day t (no look-ahead). Each day's volume is spread evenly across
the bins between its low and high.
"""
import numpy as np
import pandas as pd


def rolling_profile_levels(df: pd.DataFrame, n: int = 100, bin_pct: float = 0.005,
                           va: tuple = (0.15, 0.85)) -> pd.DataFrame:
    """Return DataFrame[poc, val, vah] for the n-day window ending at each day (inclusive).
    val/vah approximate the 70% value area as the 15th/85th percentile of volume-by-price."""
    cols = ["poc", "val", "vah"]
    out = pd.DataFrame(np.nan, index=df.index, columns=cols)
    T = len(df)
    if T < n:
        return out
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    v = df["Volume"].to_numpy(float)
    ok = np.isfinite(h) & np.isfinite(l) & np.isfinite(v) & (l > 0) & (h >= l)
    if ok.sum() < n:
        return out

    step = np.log1p(bin_pct)
    lo_k = np.floor(np.log(np.where(ok, l, 1.0)) / step).astype(int)
    hi_k = np.floor(np.log(np.where(ok, h, 1.0)) / step).astype(int)
    off = int(lo_k[ok].min())                  # array offset only; bin EDGES stay absolute
    lo_b = np.where(ok, lo_k - off, 0)
    hi_b = np.where(ok, hi_k - off, 0)
    nb = int(hi_b[ok].max()) + 1
    share = np.where(ok, v / (hi_b - lo_b + 1), 0.0)

    diff = np.zeros((T, nb + 1))
    rows = np.arange(T)
    diff[rows, lo_b] += share
    diff[rows, hi_b + 1] -= share
    daily = np.cumsum(diff, axis=1)[:, :nb]    # volume per day per bin
    cs = np.cumsum(daily, axis=0)
    win = cs.copy()
    win[n:] = cs[n:] - cs[:-n]                 # rolling n-day sum, window ends at t

    tot = win.sum(axis=1)
    cdf = np.cumsum(win, axis=1) / np.where(tot > 0, tot, np.nan)[:, None]
    poc_i = win.argmax(axis=1)
    val_i = (cdf < va[0]).sum(axis=1)
    vah_i = (cdf < va[1]).sum(axis=1)

    def price(i):
        return np.exp((np.clip(i, 0, nb - 1) + off + 0.5) * step)

    res = np.column_stack([price(poc_i), price(val_i), price(vah_i)])
    res[np.arange(T) < n - 1] = np.nan
    res[~(tot > 0)] = np.nan
    return pd.DataFrame(res, index=df.index, columns=cols)
