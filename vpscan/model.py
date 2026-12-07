"""Model, purged walk-forward validation and evaluation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .features import FEATURES

KEEP = ["date", "symbol", "score", "y_out", "xret_1d", "ret_1d", "tradable_next"]


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=300, l2_regularization=1.0, random_state=0)


def fit(train: pd.DataFrame, feats=FEATURES, max_rows: int = 800_000):
    """Target y_out = beats the day's median stock (market moves removed)."""
    tr = train.dropna(subset=["y_out"])
    if len(tr) > max_rows:
        tr = tr.sample(max_rows, random_state=0)
    m = make_model()
    m.fit(tr[feats], tr["y_out"].astype(int))
    return m


def walk_forward(ds: pd.DataFrame, feats=FEATURES, init_days: int = 500, test_days: int = 63,
                 embargo: int = 5, max_rows: int = 800_000) -> pd.DataFrame:
    """Train on the past, predict the next block, roll forward. `embargo` days between train and
    test stop overlapping label windows from leaking."""
    d = ds.dropna(subset=["y_out"]).sort_values("date")
    dates = np.sort(d["date"].unique())
    out, i = [], init_days
    while i < len(dates):
        tr = d[d["date"] <= dates[i - embargo - 1]]
        te = d[d["date"].isin(dates[i:i + test_days])]
        m = fit(tr, feats, max_rows)
        out.append(te.assign(score=m.predict_proba(te[feats])[:, 1])[KEEP])
        i += test_days
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=KEEP)


def evaluate(oos: pd.DataFrame, top_k: int = 20, cost: float = 0.003):
    """Daily top-K picks, after round-trip cost. Only tradable (not circuit-locked) rows count."""
    d = oos[oos["tradable_next"].astype(bool)]
    rows = []
    for dt, g in d.groupby("date"):
        if len(g) < top_k * 3:
            continue
        ic = g["score"].rank().corr(g["xret_1d"].rank())
        top = g.nlargest(top_k, "score")
        rows.append((dt, ic, top["ret_1d"].mean() - cost, (top["ret_1d"] > 0).mean(),
                     g["ret_1d"].mean(), top["xret_1d"].mean()))
    daily = pd.DataFrame(rows, columns=["date", "ic", "top_net", "top_hit", "universe", "top_excess"]
                         ).set_index("date")
    if daily.empty:
        return {"days": 0}, daily
    n = len(daily)
    try:
        auc = roc_auc_score(d["y_out"], d["score"])
    except ValueError:
        auc = np.nan
    s = {"days": n, "ic_mean": daily.ic.mean(), "ic_t": daily.ic.mean() / daily.ic.std() * np.sqrt(n),
         "top_net_mean": daily.top_net.mean(), "universe_mean": daily.universe.mean(),
         "edge_vs_universe": (daily.top_net - daily.universe).mean(),
         "top_hit": daily.top_hit.mean(), "auc": auc}
    return s, daily
