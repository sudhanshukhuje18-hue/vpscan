# vpscan - self-evaluating stock pattern research system

Finds what separates next-day winners from losers using your volume-profile features, validates it
without look-ahead, logs live picks before outcomes are known, and retrains weekly (a new model only
replaces the old one if it wins on unseen recent weeks).

## Setup (repo root = the same GitHub repo as your scanner)
1. Copy the `vpscan/`, `app/`, `tests/`, `.github/` folders, `requirements.txt` into the repo root.
   Keep `my_stocks.csv`, `bse_scrips.csv`, `EQUITY_L.csv` (and optional `SME_EQUITY_L.csv`) in the root.
   Note: if your scanner and this project share `requirements.txt`, merge the two lists.
2. Local run (your PC):  `pip install -r requirements.txt pytest`
   - `python -m pytest tests`                      -> checks the logic on synthetic data
   - `python -m vpscan.jobs.research --max-tickers 300`  -> quick research run (minutes)
   - `python -m vpscan.jobs.research`              -> full run: feature report, walk-forward, rules
3. Create the first champion: `python -m vpscan.jobs.weekly_retrain`
4. In GitHub: Settings -> Actions -> General -> Workflow permissions -> "Read and write".
   The `daily-signals` (Mon-Fri 16:45 IST) and `weekly-retrain` (Sat) workflows then run on their own.
5. Dashboard: `streamlit run app/dashboard.py` (or deploy it as a second Streamlit app).

## Read the results honestly
- `reports/feature_report.csv`: daily rank-IC per feature. |t| > 3 is the minimum to take seriously.
- Walk-forward summary: need ic_mean > ~0.02 with ic_t > 2-3 AND edge_vs_universe > 0 after costs.
- The model only counts as `deployable` when its unseen holdout passes those checks.
- Paper-trade 2-3 months before risking money. Historical tests use today's stock list (survivorship bias).
