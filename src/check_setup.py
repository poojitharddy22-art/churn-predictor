"""Quick sanity check that the environment and data are ready."""
import pandas as pd
import sklearn, xgboost, shap, streamlit
from dotenv import load_dotenv

load_dotenv()  # reads the .env file into environment variables

df = pd.read_csv("data/raw/telco_churn.csv")
print("scikit-learn:", sklearn.__version__)
print("xgboost:", xgboost.__version__)
print("Rows, columns:", df.shape)
print("Churn counts:\n", df["Churn"].value_counts())