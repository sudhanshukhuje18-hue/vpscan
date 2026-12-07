"""Streamlit dashboard: live track record of the model's logged picks.  streamlit run app/dashboard.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vpscan.store import HISTORY_FILE, SUMMARY_FILE, load_meta, read_log  # noqa: E402

st.set_page_config(page_title="VP model tracker", layout="wide")
st.title("Volume-profile model: live track record")
st.caption("Picks are logged before outcomes are known and never edited. Not investment advice.")

meta, log = load_meta(), read_log()
c1, c2, c3 = st.columns(3)
c1.metric("Model version", meta.get("version", "none"))
c2.metric("Deployable (holdout edge)", "Yes" if meta.get("deployable") else "No")
c3.metric("Trained through", meta.get("train_end", "-"))
if meta.get("holdout"):
    st.write("Latest unseen-holdout metrics:", {k: round(v, 4) for k, v in meta["holdout"].items()})

tab_live, tab_today, tab_hist = st.tabs(["Live track record", "Latest picks", "Model history"])

with tab_live:
    k = st.slider("Top K picks per day", 5, 100, 20, 5)
    cost = st.number_input("Round-trip cost (%)", 0.0, 2.0, 0.30, 0.05) / 100
    done = log[log["ret_1d"].notna() & (pd.to_numeric(log["tradable_next"], errors="coerce") == 1) & (log["rank"] <= k)]
    if done.empty:
        st.info("No completed outcomes yet. The first results appear the day after the first logged picks.")
    else:
        daily = done.groupby("signal_date").agg(top_ret=("ret_1d", "mean"), hit=("ret_1d", lambda s: (s > 0).mean()),
                                                n=("ret_1d", "size"))
        daily["top_net"] = daily["top_ret"] - cost
        if SUMMARY_FILE.exists():
            summ = pd.read_csv(SUMMARY_FILE).set_index("signal_date")
            daily = daily.join(summ[["universe_ret_1d"]])
        daily["equity_top"] = (1 + daily["top_net"]).cumprod()
        if "universe_ret_1d" in daily:
            daily["equity_universe"] = (1 + daily["universe_ret_1d"].fillna(0)).cumprod()
        st.line_chart(daily[[c for c in ("equity_top", "equity_universe") if c in daily]])
        m1, m2, m3 = st.columns(3)
        m1.metric("Days tracked", len(daily))
        m2.metric("Avg daily net return", f"{daily['top_net'].mean():.3%}")
        m3.metric("Avg hit rate", f"{daily['hit'].mean():.1%}")
        st.dataframe(daily.round(4), use_container_width=True)

with tab_today:
    if log.empty:
        st.info("Nothing logged yet.")
    else:
        last = log["signal_date"].max()
        st.subheader(f"Picks for {last}")
        st.dataframe(log[log["signal_date"] == last].sort_values("rank"), use_container_width=True)

with tab_hist:
    if HISTORY_FILE.exists():
        st.dataframe(pd.read_csv(HISTORY_FILE).iloc[::-1], use_container_width=True)
    else:
        st.info("No retraining history yet.")
