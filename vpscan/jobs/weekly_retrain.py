"""Retrain a challenger; promote it only if it beats the champion on the most recent unseen weeks."""
import time
from datetime import datetime, timezone

import numpy as np

from ..data_yahoo import download, download_index
from ..dataset import build_dataset
from ..features import FEATURES
from ..model import evaluate, fit
from ..store import HISTORY_FILE, append_csv, load_meta, load_model, save_meta, save_model
from ..universe import build_universe

HOLDOUT, EMBARGO, MARGIN_IC, MIN_TURNOVER = 60, 5, 0.003, 0.5


def _score(model, hold):
    return evaluate(hold.assign(score=model.predict_proba(hold[FEATURES])[:, 1]))[0]


def run(ds) -> dict:
    lab = ds.dropna(subset=["y_out"])
    dates = np.sort(lab["date"].unique())
    if len(dates) < 300:
        print("Not enough labelled history yet.")
        return {}
    train = lab[lab["date"] <= dates[-HOLDOUT - EMBARGO - 1]]
    hold = lab[lab["date"] >= dates[-HOLDOUT]]
    chall = fit(train)
    s_ch = _score(chall, hold)
    champ = load_model("champion_eval")
    s_cp = _score(champ, hold) if champ is not None else None
    promote = champ is None or (s_ch.get("ic_mean", -1) > s_cp.get("ic_mean", -1) + MARGIN_IC
                                and s_ch.get("edge_vs_universe", -1) >= s_cp.get("edge_vs_universe", -1))
    chosen = s_ch if promote else s_cp
    deployable = bool(chosen.get("ic_mean", 0) > 0 and chosen.get("ic_t", 0) > 2
                      and chosen.get("edge_vs_universe", 0) > 0)
    append_csv(HISTORY_FILE, {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "promoted": promote, "deployable": deployable,
                              **{f"challenger_{k}": v for k, v in s_ch.items()},
                              **{f"champion_{k}": v for k, v in (s_cp or {}).items()}})
    meta = load_meta()
    if promote:
        save_model("champion_eval", chall)
        save_model("champion_live", fit(lab[lab["date"] <= dates[-EMBARGO - 1]]))  # refit on all data
        meta = {"version": time.strftime("%Y%m%d-%H%M"), "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "train_end": str(dates[-EMBARGO - 1])[:10], "min_turnover": MIN_TURNOVER}
    meta.update({"deployable": deployable, "holdout": {k: float(v) for k, v in chosen.items()}})
    save_meta(meta)
    print("promoted" if promote else "kept champion", "| deployable:", deployable, "|", chosen)
    return meta


def main():
    prices = download(build_universe(), "6y")
    ds = build_dataset(prices, download_index("6y"), min_turnover=MIN_TURNOVER)
    run(ds)


if __name__ == "__main__":
    main()
