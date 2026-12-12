"""Compare models properly: cross-validation, test metrics, and threshold tuning."""
import matplotlib
matplotlib.use("Agg")  # draw to files, don't open windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data import load_and_clean
from features import build_preprocessor

# ---- Business assumptions (made-up numbers: replace with real ones) ----------
COST_MISSED_CHURNER = 300  # revenue lost when a customer leaves and we did nothing
COST_FALSE_ALARM = 60      # cost of a retention offer sent to someone who'd have stayed

# ---- 1. Data and split (same split as Stage 4) -------------------------------
df = load_and_clean()
X, y = df.drop(columns=["Churn"]), df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---- 2. Candidate models ------------------------------------------------------
models = {
    "Logistic regression": LogisticRegression(max_iter=1000),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
    ),
}
pipes = {
    name: Pipeline([("prep", build_preprocessor()), ("model", clf)])
    for name, clf in models.items()
}

# ---- 3. Cross-validation: 5 mini exams, all inside the TRAINING set -----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = {}
print("Cross-validated ROC-AUC (training data only):")
for name, pipe in pipes.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    cv_auc[name] = scores.mean()
    print(f"  {name:20s} {scores.mean():.3f} (+/- {scores.std():.3f})")

# ---- 4. Final exam on the hidden test set, at the default 0.5 cut-off ---------
print("\nTest set results at threshold 0.50:")
fig, ax = plt.subplots(figsize=(6, 5))
for name, pipe in pipes.items():
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"  {name:20s} AUC {roc_auc_score(y_test, proba):.3f} | "
          f"precision {precision_score(y_test, pred):.3f} | "
          f"recall {recall_score(y_test, pred):.3f} | F1 {f1_score(y_test, pred):.3f}")
    RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Coin flip")
ax.set_title("ROC curve: how well each model ranks risky customers")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/roc_curve.png", dpi=150)
plt.close(fig)

# ---- 5. Choose the best model by cross-validated AUC --------------------------
best_name = max(cv_auc, key=cv_auc.get)
best = pipes[best_name]
print(f"\nBest model by cross-validation: {best_name}")

# ---- 6. Pick a threshold using TRAINING data only (out-of-fold predictions) ---
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]


def total_cost(y_true, proba, threshold):
    """Money lost to missed churners plus money spent on false alarms."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return fn * COST_MISSED_CHURNER + fp * COST_FALSE_ALARM


thresholds = [round(t / 100, 2) for t in range(5, 95, 5)]
rows = []
for t in thresholds:
    pred = (oof >= t).astype(int)
    rows.append({
        "threshold": t,
        "precision": precision_score(y_train, pred),
        "recall": recall_score(y_train, pred),
        "cost": total_cost(y_train, oof, t),
    })
table = pd.DataFrame(rows).round(3)
print("\nThreshold sweep (training data, out-of-fold):")
print(table.to_string(index=False))

best_threshold = float(table.loc[table["cost"].idxmin(), "threshold"])
print(f"\nCheapest threshold: {best_threshold}")

# ---- 7. Final test-set check at the chosen threshold --------------------------
proba_test = best.predict_proba(X_test)[:, 1]
for label, t in [("default 0.50", 0.5), (f"tuned {best_threshold}", best_threshold)]:
    pred = (proba_test >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"\nTest set, {label}: caught {tp} of {tp + fn} churners | "
          f"{fp} false alarms | cost ${total_cost(y_test, proba_test, t):,}")
    print(f"  precision {precision_score(y_test, pred):.3f} | recall {recall_score(y_test, pred):.3f}")

pred = (proba_test >= best_threshold).astype(int)
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Stayed", "Churned"], cmap="Blues"
)
plt.title(f"Confusion matrix ({best_name}, threshold {best_threshold})")
plt.tight_layout()
plt.savefig("reports/figures/confusion_matrix.png", dpi=150)
plt.close()
print("\nSaved: reports/figures/roc_curve.png, confusion_matrix.png")