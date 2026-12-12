"""Defines how raw columns are turned into numbers for the model."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Numeric columns: will be scaled
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

# Already 0/1, so we leave it alone
PASSTHROUGH = ["SeniorCitizen"]

# Text columns: will be one-hot encoded
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted preparation step (fitting happens inside the pipeline)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            # handle_unknown="ignore": if the app sees a category it never saw
            # in training, it won't crash
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("pass", "passthrough", PASSTHROUGH),
        ],
        remainder="drop",
    )