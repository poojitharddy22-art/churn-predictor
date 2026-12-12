"""Load the raw Telco churn data and clean it."""
from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/telco_churn.csv")
CLEAN_PATH = Path("data/processed/churn_clean.csv")


def load_and_clean(path: Path = RAW_PATH) -> pd.DataFrame:
    """Return a cleaned copy of the dataset, ready for modeling."""
    df = pd.read_csv(path)

    # TotalCharges arrives as text because 11 new customers have a blank.
    # Convert to numbers; blanks become NaN, then we fill with 0
    # (these customers have not been billed yet).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Turn the label into numbers: Yes -> 1, No -> 0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # customerID is just a unique label; the model could memorize it
    df = df.drop(columns=["customerID"])

    return df


if __name__ == "__main__":
    df = load_and_clean()
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved cleaned data to {CLEAN_PATH}")
    print("Shape:", df.shape)
    print(f"Churn rate: {df['Churn'].mean():.1%}")
    print("Missing values:", int(df.isna().sum().sum()))