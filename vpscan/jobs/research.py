"""Phases 1-3: build the historical dataset, find what separates winners from losers, and validate a
model with purged walk-forward testing.   Run:  python -m vpscan.jobs.research [--period 6y] [--cache]"""
import argparse
from pathlib import Path

import joblib

from ..analysis import feature_report
from ..data_yahoo import download, download_index
from ..dataset import build_dataset
from ..explain import importance, rules
from ..features import FEATURES
from ..model import evaluate, fit, walk_forward
from ..store import ROOT
from ..universe import build_universe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="6y")
    ap.add_argument("--cache", action="store_true", help="reuse data/dataset.joblib if present")
    ap.add_argument("--min-turnover", type=float, default=0.5)
    ap.add_argument("--max-tickers", type=int, default=0, help="0 = all (use e.g. 300 for a quick test)")
    a = ap.parse_args()

    rep_dir = ROOT / "reports"
    rep_dir.mkdir(exist_ok=True)
    cache = ROOT / "data" / "dataset.joblib"
    if a.cache and cache.exists():
        ds = joblib.load(cache)
    else:
        tickers = build_universe()
        if a.max_tickers:
            tickers = tickers[:a.max_tickers]
        print(f"{len(tickers)} tickers")
        prices = download(tickers, a.period)
        ds = build_dataset(prices, download_index(a.period), min_turnover=a.min_turnover)
        cache.parent.mkdir(exist_ok=True)
        joblib.dump(ds, cache, compress=3)
    print(f"dataset: {len(ds):,} rows, {ds['symbol'].nunique()} stocks, {ds['date'].min().date()} to {ds['date'].max().date()}")

    rep = feature_report(ds)
    rep.to_csv(rep_dir / "feature_report.csv", index=False)
    print("\n=== Features ranked by |t-stat| of daily rank-IC (next-day excess return) ===")
    print(rep.head(15).round(4).to_string(index=False))

    oos = walk_forward(ds)
    summ, daily = evaluate(oos)
    daily.to_csv(rep_dir / "walk_forward_daily.csv")
    print("\n=== Purged walk-forward results (out-of-sample, after costs) ===")
    for k, v in summ.items():
        print(f"{k:>18}: {v:.4f}" if isinstance(v, float) else f"{k:>18}: {v}")

    lab = ds.dropna(subset=["y_out"])
    model = fit(lab)
    imp = importance(model, lab)
    imp.to_csv(rep_dir / "importance.csv", index=False)
    (rep_dir / "rules.txt").write_text(rules(lab))
    print("\n=== Permutation importance (top 10) ===")
    print(imp.head(10).round(5).to_string(index=False))
    print("\n=== Readable rules (shallow tree) ===")
    print((rep_dir / "rules.txt").read_text())


if __name__ == "__main__":
    main()
