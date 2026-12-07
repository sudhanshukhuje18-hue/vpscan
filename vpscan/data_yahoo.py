"""Yahoo Finance downloads (prices adjusted for splits/bonuses)."""
import time

import pandas as pd
import yfinance as yf

COLS = ["Open", "High", "Low", "Close", "Volume"]


def _pick(data, t):
    try:
        return data[t]
    except KeyError:
        return data


def download(tickers: list, period: str = "6y", chunk: int = 100, retries: int = 2) -> dict:
    out = {}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        data = None
        for a in range(retries + 1):
            try:
                data = yf.download(batch, period=period, interval="1d", group_by="ticker",
                                   auto_adjust=True, threads=True, progress=False)
                break
            except Exception:
                time.sleep(2 * (a + 1))
        if data is None or data.empty:
            continue
        for t in batch:
            try:
                d = _pick(data, t)[COLS].dropna(subset=["Close"])
                if len(d):
                    out[t] = d
            except Exception:
                pass
        print(f"downloaded {min(i + chunk, len(tickers))}/{len(tickers)} ({len(out)} with data)", flush=True)
    return out


def download_index(period: str = "6y", ticker: str = "^NSEI") -> pd.DataFrame:
    d = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d[COLS].dropna(subset=["Close"])
