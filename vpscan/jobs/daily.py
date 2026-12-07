"""Daily job (after market close): 1) record outcomes of yesterday's picks, 2) log today's new picks.
Log rows are only ever appended; outcome cells are filled once and never rewritten."""
import pandas as pd

from ..data_yahoo import download, download_index
from ..dataset import build_dataset
from ..features import FEATURES
from ..store import LOG_COLUMNS, SUMMARY_FILE, append_csv, load_meta, load_model, read_log, write_log
from ..universe import build_universe

TOP_N = 100


def fill_outcomes(log: pd.DataFrame, ds: pd.DataFrame) -> pd.DataFrame:
    if log.empty:
        return log
    lab = ds.dropna(subset=["ret_1d"])[["date", "symbol", "ret_1d", "xret_1d", "tradable_next"]].copy()
    lab["signal_date"] = lab["date"].dt.strftime("%Y-%m-%d")
    lab = lab.drop(columns="date")
    lab["tradable_next"] = lab["tradable_next"].astype(float)
    key = ["signal_date", "symbol"]
    l2 = log.set_index(key)
    u = lab.set_index(key)
    u = u[~u.index.duplicated()]
    for c in ["ret_1d", "xret_1d", "tradable_next"]:
        l2[c] = pd.to_numeric(l2[c], errors="coerce").combine_first(u[c])
    return l2.reset_index()[LOG_COLUMNS]


def update_summary(log: pd.DataFrame, ds: pd.DataFrame) -> None:
    done = set(pd.read_csv(SUMMARY_FILE)["signal_date"].astype(str)) if SUMMARY_FILE.exists() else set()
    filled = set(log.loc[log["ret_1d"].notna(), "signal_date"].astype(str)) - done
    for sd in sorted(filled):
        g = ds[(ds["date"] == pd.Timestamp(sd)) & ds["tradable_next"].fillna(False).astype(bool)].dropna(subset=["ret_1d"])
        append_csv(SUMMARY_FILE, {"signal_date": sd, "universe_ret_1d": float(g["ret_1d"].mean()),
                                  "universe_n": len(g), "mkt_ret_1d": float(g["mkt_ret_1d"].mean())})


def main():
    model = load_model("champion_live")
    meta = load_meta()
    if model is None:
        print("No champion model yet: run `python -m vpscan.jobs.weekly_retrain` first.")
        return
    prices = download(build_universe(), "15mo")
    ds = build_dataset(prices, download_index("15mo"), min_turnover=meta.get("min_turnover", 0.5))
    if ds.empty:
        print("No data.")
        return
    last = ds["date"].max()
    last_s = last.strftime("%Y-%m-%d")
    log = fill_outcomes(read_log(), ds)
    if (log["signal_date"].astype(str) == last_s).any():
        print(f"{last_s} already logged.")
    else:
        live = ds[ds["date"] == last].copy()
        live["score"] = model.predict_proba(live[FEATURES])[:, 1]
        top = live.nlargest(TOP_N, "score").reset_index(drop=True)
        new = pd.DataFrame({"signal_date": last_s, "symbol": top["symbol"], "rank": top.index + 1,
                            "score": top["score"].round(4), "model_version": meta.get("version", ""),
                            "deployable": meta.get("deployable", False), "close": top["close"].round(2),
                            "ret_1d": float("nan"), "xret_1d": float("nan"), "tradable_next": float("nan")})
        log = pd.concat([log, new], ignore_index=True)[LOG_COLUMNS]
        print(f"logged {len(new)} picks for {last_s}")
    write_log(log)
    update_summary(log, ds)


if __name__ == "__main__":
    main()
