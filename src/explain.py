"""Explain WHY the model flags customers, using SHAP."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data import load_and_clean
from features import build_preprocessor

df = load_and_clean()
X, y = df.drop(columns=["Churn"]), df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipe = Pipeline([
    ("prep", build_preprocessor()),
    ("model", XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
    )),
])
pipe.fit(X_train, y_train)

# SHAP needs the numbers the model actually sees, so we apply the prep step
# ourselves, and keep readable column names (drop the "cat__"/"num__" prefixes).
prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
X_test_t = pd.DataFrame(prep.transform(X_test), columns=names)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test_t)

# Chart 1: which features matter most across ALL customers?
plt.figure()
shap.plots.beeswarm(shap_values, max_display=12, show=False)
plt.tight_layout()
plt.savefig("reports/figures/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# Chart 2: why did the model flag ONE specific customer?
probs = pipe.predict_proba(X_test)[:, 1]
i = int(probs.argmax())  # the customer the model is most worried about
print(f"Highest-risk test customer: predicted churn probability {probs[i]:.0%}, "
      f"actual outcome: {'churned' if y_test.iloc[i] == 1 else 'stayed'}")
plt.figure()
shap.plots.waterfall(shap_values[i], max_display=10, show=False)
plt.tight_layout()
plt.savefig("reports/figures/shap_one_customer.png", dpi=150, bbox_inches="tight")
plt.close()

# Text version: top features by average impact
importance = pd.Series(abs(shap_values.values).mean(axis=0), index=names)
print("\nMost influential features (average impact):")
print(importance.sort_values(ascending=False).head(8).round(3).to_string())
print("\nSaved: reports/figures/shap_summary.png, shap_one_customer.png")