"""Forward-return labels. Signal at close of day t; entry at the OPEN of t+1 (the price you could get)."""
import numpy as np
import pandas as pd

HORIZONS = (1, 3, 5)


def stock_labels(df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    entry = df["Open"].shift(-1)
    out = pd.DataFrame(index=df.index)
    for k in horizons:
        out[f"ret_{k}d"] = df["Close"].shift(-k) / entry - 1
    # a stock locked at one price all day (circuit) or with no volume cannot be bought
    out["tradable_next"] = ((df["High"].shift(-1) > df["Low"].shift(-1)) & (df["Volume"].shift(-1) > 0))
    return out


def market_labels(index_df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    entry = index_df["Open"].shift(-1)
    return pd.DataFrame({f"mkt_ret_{k}d": index_df["Close"].shift(-k) / entry - 1 for k in horizons})
