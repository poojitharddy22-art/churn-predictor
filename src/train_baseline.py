"""Compare a do-nothing baseline against a first real model."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data import load_and_clean
from features import build_preprocessor

# 1. Load the cleaned data and separate features (X) from the label (y)
df = load_and_clean()
X = df.drop(columns=["Churn"])  # the clues
y = df["Churn"]                 # the answer

# 2. Hide 20% of customers for the final exam
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train:", X_train.shape, "| Test:", X_test.shape)
print(f"Churn rate  train: {y_train.mean():.1%}  test: {y_test.mean():.1%}")

# 3. Two models to compare
models = {
    "Baseline (always 'stays')": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(max_iter=1000),
}

pipelines = {}
for name, clf in models.items():
    # Pipeline = prepare the data, then predict
    pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
    pipe.fit(X_train, y_train)           # LEARN from training customers only
    preds = pipe.predict(X_test)         # PREDICT for customers it never saw
    pipelines[name] = pipe

    print(f"\n{name}")
    print(f"  Accuracy: {accuracy_score(y_test, preds):.3f}")
    print(f"  Recall:   {recall_score(y_test, preds):.3f}  (share of real churners caught)")

# 4. Look at the probabilities for the first 5 test customers
best = pipelines["Logistic regression"]
probs = best.predict_proba(X_test)[:, 1]   # column 1 = probability of churn
print("\nChurn probability, first 5 test customers:", probs[:5].round(2))
print("What really happened:                      ", y_test.iloc[:5].tolist())

# 5. Peek inside: which features push toward leaving or staying?
names = best.named_steps["prep"].get_feature_names_out()
weights = pd.Series(best.named_steps["model"].coef_[0], index=names).sort_values()
print("\nPush toward STAYING:\n", weights.head(5).round(2))
print("\nPush toward LEAVING:\n", weights.tail(5).round(2))