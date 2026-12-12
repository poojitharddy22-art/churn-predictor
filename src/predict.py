"""Load the saved model, score customers, and explain predictions."""
from pathlib import Path

import joblib
import pandas as pd
import shap

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"


def load_bundle(path: Path = MODEL_PATH) -> dict:
    """Load the saved model plus its threshold, options and reference data."""
    return joblib.load(path)


def score(bundle: dict, df: pd.DataFrame):
    """Return the churn probability (0 to 1) for every row of df."""
    return bundle["pipeline"].predict_proba(df[bundle["columns"]])[:, 1]


def score_batch(bundle: dict, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Score a table of customers (e.g. an uploaded CSV), riskiest first."""
    if threshold is None:
        threshold = bundle["threshold"]
    df = df.copy()
    # Same fix as in data.py: blanks in TotalCharges become 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    out = df.copy()
    out["churn_probability"] = score(bundle, df)
    out["at_risk"] = out["churn_probability"] >= threshold
    return out.sort_values("churn_probability", ascending=False)


def explain(bundle: dict, row: pd.DataFrame) -> pd.Series:
    """Per-feature push on ONE customer's risk, biggest pushes first.

    Positive = raises churn risk, negative = lowers it (in log-odds units).
    """
    pipe = bundle["pipeline"]
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    x = prep.transform(row[bundle["columns"]])
    explainer = shap.LinearExplainer(model, bundle["background"])
    values = explainer.shap_values(x)[0]
    series = pd.Series(values, index=bundle["feature_names"])
    return series.sort_values(key=abs, ascending=False)


def pretty(name: str) -> str:
    """'Contract_Month-to-month' -> 'Contract: Month-to-month'."""
    return name.replace("_", ": ", 1) if "_" in name else name