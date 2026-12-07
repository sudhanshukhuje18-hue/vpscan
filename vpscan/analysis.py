"""Which features separate next-day winners from losers? (daily rank-IC + decile spreads)"""
import numpy as np
import pandas as pd

from .features import FEATURES


def feature_report(ds: pd.DataFrame, target: str = "xret_1d", feats=FEATURES) -> pd.DataFrame:
    d = ds[ds["tradable_next"].fillna(False).astype(bool)].dropna(subset=[target])
    ry = d.groupby("date")[target].rank(pct=True)
    rows = []
    for f in feats:
        x = d[f]
        m = x.notna()
        rx = x[m].groupby(d.loc[m, "date"]).rank(pct=True)
        t = pd.DataFrame({"date": d.loc[m, "date"], "rx": rx, "ry": ry[m]})
        t["xy"], t["xx"], t["yy"] = t.rx * t.ry, t.rx ** 2, t.ry ** 2
        g = t.groupby("date").agg(n=("rx", "size"), mx=("rx", "mean"), my=("ry", "mean"),
                                  mxy=("xy", "mean"), mxx=("xx", "mean"), myy=("yy", "mean"))
        g = g[g.n >= 30]
        cov = g.mxy - g.mx * g.my
        ic = cov / np.sqrt((g.mxx - g.mx ** 2) * (g.myy - g.my ** 2))
        ic = ic.replace([np.inf, -np.inf], np.nan).dropna()
        if len(ic) < 20:
            continue
        dec = np.minimum((t["rx"] * 10).astype(int), 9)
        by = d.loc[m, target].groupby(dec).mean()
        rows.append({
            "feature": f, "ic_mean": ic.mean(), "ic_t": ic.mean() / ic.std() * np.sqrt(len(ic)),
            "ic_pos_days": (ic > 0).mean(), "top_decile_xret": by.get(9, np.nan),
            "bottom_decile_xret": by.get(0, np.nan), "spread": by.get(9, np.nan) - by.get(0, np.nan),
            "days": len(ic),
        })
    rep = pd.DataFrame(rows)
    if rep.empty:
        return rep
    rep["significant"] = rep["ic_t"].abs() > 3.0        # crude guard against testing-many-features luck
    return rep.reindex(rep["ic_t"].abs().sort_values(ascending=False).index).reset_index(drop=True)
