"""File locations and model registry (champion / challenger)."""
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOGS, MODELS = ROOT / "logs", ROOT / "models"
LOG_FILE = LOGS / "predictions_log.csv"
SUMMARY_FILE = LOGS / "daily_summary.csv"
HISTORY_FILE = LOGS / "model_history.csv"
META_FILE = MODELS / "meta.json"
LOG_COLUMNS = ["signal_date", "symbol", "rank", "score", "model_version", "deployable", "close",
               "ret_1d", "xret_1d", "tradable_next"]


def load_meta() -> dict:
    return json.loads(META_FILE.read_text()) if META_FILE.exists() else {}


def save_meta(meta: dict) -> None:
    MODELS.mkdir(exist_ok=True)
    META_FILE.write_text(json.dumps(meta, indent=2, default=float))


def load_model(name: str):
    p = MODELS / f"{name}.joblib"
    return joblib.load(p) if p.exists() else None


def save_model(name: str, model) -> None:
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / f"{name}.joblib", compress=3)


def read_log() -> pd.DataFrame:
    if LOG_FILE.exists():
        return pd.read_csv(LOG_FILE, dtype={"signal_date": str})
    return pd.DataFrame(columns=LOG_COLUMNS)


def write_log(df: pd.DataFrame) -> None:
    LOGS.mkdir(exist_ok=True)
    df.to_csv(LOG_FILE, index=False)


def append_csv(path: Path, row: dict) -> None:
    LOGS.mkdir(exist_ok=True)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
