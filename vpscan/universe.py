"""Build the list of Yahoo tickers from the files in the repo root (same rules as the scanner app):
EQUITY_L.csv (+ optional SME_EQUITY_L.csv), my_stocks.csv (TradingView export), bse_scrips*.csv."""
import io
import re

import numpy as np
import pandas as pd

from .store import ROOT


def _split(sym: str, ex: str = ""):
    sym = sym.strip().upper()
    if ":" in sym:
        ex, sym = sym.split(":", 1)
    sym = sym.strip()
    if sym.endswith(".NS"):
        sym = sym[:-3]
    return sym, ex.strip().upper()


def read_my_list(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    col = next((low[k] for k in ("symbol", "ticker") if k in low), df.columns[0])
    exc, pcol = low.get("exchange"), low.get("price")
    vcol = next((c for c in df.columns if c.lower().startswith("volume")), None)
    rows = []
    for i, v in df[col].dropna().items():
        sym, ex = _split(str(v), str(df.at[i, exc]) if exc else "")
        turn = np.nan
        if pcol and vcol:
            turn = pd.to_numeric(df.at[i, pcol], errors="coerce") * pd.to_numeric(df.at[i, vcol], errors="coerce") / 1e7
        rows.append((sym, ex, turn))
    return pd.DataFrame(rows, columns=["sym", "ex", "turn"]).drop_duplicates("sym")


def read_bse_map(path) -> dict:
    df = pd.read_csv(path, index_col=False)            # BSE rows carry trailing commas
    low = {str(c).strip().lower(): c for c in df.columns}
    idc = next((low[k] for k in ("security id", "tckrsymb", "scrip id", "scrip_id", "symbol") if k in low), None)
    cc = next((low[k] for k in ("security code", "fininstrmid", "sc_code", "scrip code", "scrip_cd", "code") if k in low), None)
    if not idc or not cc:
        return {}
    codes = pd.to_numeric(df[cc], errors="coerce")
    return {str(s).strip().upper(): str(int(c)) for s, c in zip(df[idc], codes) if c == c}


def build_universe(min_turn: float = 0.2) -> list:
    nse_all, nse_eq = set(), set()
    for name in ("EQUITY_L.csv", "SME_EQUITY_L.csv"):
        p = ROOT / name
        if p.exists():
            df = pd.read_csv(p)
            df.columns = [c.strip() for c in df.columns]
            df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
            nse_all |= set(df["SYMBOL"])
            if name == "EQUITY_L.csv":
                nse_eq |= set(df.loc[df["SERIES"].astype(str).str.strip() == "EQ", "SYMBOL"])
    bse = {}
    for f in sorted(ROOT.glob("bse_scrips*.csv")):
        bse.update(read_bse_map(f))
    tickers = {s + ".NS" for s in nse_eq}
    mine = ROOT / "my_stocks.csv"
    if mine.exists():
        for r in read_my_list(mine).itertuples(index=False):
            if r.turn == r.turn and r.turn < min_turn:
                continue
            t = r.sym
            if t.endswith(".BO"):
                tickers.add(t)
            elif t.isdigit():
                tickers.add(t + ".BO")
            else:
                hit = next((c for c in (t, t.replace("_", "-")) if c in nse_all), None)
                if hit and r.ex != "BSE":
                    tickers.add(hit + ".NS")
                elif t in bse:
                    tickers.add(bse[t] + ".BO")
    return sorted(tickers)
