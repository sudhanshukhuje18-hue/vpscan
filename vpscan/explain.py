"""Explain what the model learned: shallow-tree rules + permutation importance."""
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, export_text

from .features import FEATURES


def rules(ds: pd.DataFrame, feats=FEATURES, depth: int = 3) -> str:
    d = ds.dropna(subset=["y_out"])
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(500, len(d) // 200), random_state=0)
    clf.fit(d[feats].fillna(-9), d["y_out"].astype(int))
    return export_text(clf, feature_names=list(feats))


def importance(model, ds: pd.DataFrame, feats=FEATURES, sample: int = 30000) -> pd.DataFrame:
    d = ds.dropna(subset=["y_out"])
    d = d.sample(min(sample, len(d)), random_state=0)
    r = permutation_importance(model, d[feats], d["y_out"].astype(int), scoring="roc_auc",
                               n_repeats=3, random_state=0)
    return (pd.DataFrame({"feature": feats, "importance": r.importances_mean})
            .sort_values("importance", ascending=False).reset_index(drop=True))
