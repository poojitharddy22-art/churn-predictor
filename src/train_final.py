"""Train the final model, choose a threshold, and save everything the app needs."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from data import load_and_clean
from features import CATEGORICAL, NUMERIC, build_preprocessor

# Business assumptions (made-up numbers: replace with real ones)
COST_MISSED_CHURNER = 300
COST_FALSE_ALARM = 60

MODEL_PATH = Path("models/churn_model.joblib")

# 1. Data and the same split as before
df = load_and_clean()
X, y = df.drop(columns=["Churn"]), df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. The final model: preparation + logistic regression
pipe = Pipeline([
    ("prep", build_preprocessor()),
    ("model", LogisticRegression(max_iter=1000)),
])


def total_cost(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return fn * COST_MISSED_CHURNER + fp * COST_FALSE_ALARM


# 3. Pick the threshold from TRAINING data only (out-of-fold predictions)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
thresholds = [round(t, 2) for t in np.arange(0.05, 0.90, 0.05)]
costs = [total_cost(y_train, oof, t) for t in thresholds]
best_threshold = thresholds[int(np.argmin(costs))]
print(f"Chosen threshold (cheapest on training data): {best_threshold}")

# 4. Train on the training set and check on the hidden test set
pipe.fit(X_train, y_train)
proba = pipe.predict_proba(X_test)[:, 1]
pred = (proba >= best_threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "auc": roc_auc_score(y_test, proba),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "cost_tuned": int(total_cost(y_test, proba, best_threshold)),
    "cost_default": int(total_cost(y_test, proba, 0.5)),
}
print(f"Test AUC {metrics['auc']:.3f} | caught {tp} of {tp + fn} churners | {fp} false alarms")
print(f"Cost at 0.5: ${metrics['cost_default']:,}  ->  at {best_threshold}: ${metrics['cost_tuned']:,}")

# 5. Save everything the app needs in ONE file
prep = pipe.named_steps["prep"]
feature_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
background = prep.transform(X_train.sample(100, random_state=42))  # reference for explanations

bundle = {
    "pipeline": pipe,
    "threshold": best_threshold,
    "columns": list(X.columns),
    "feature_names": feature_names,
    "background": background,
    "options": {c: sorted(X[c].unique().tolist()) for c in CATEGORICAL},
    "ranges": {c: (float(X[c].min()), float(X[c].max())) for c in NUMERIC},
    "metrics": metrics,
}
MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(bundle, MODEL_PATH)
print(f"Saved model to {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")