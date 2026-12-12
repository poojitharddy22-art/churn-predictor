# 📉 Customer Churn Predictor

Predicts which telecom customers are likely to cancel, explains **why** for each
customer, and suggests which retention offer would most reduce their risk.

![App screenshot](reports/figures/app_single.png)

<!-- ✏️ After 7.5, replace the line above with your demo GIF:
![Demo](reports/figures/demo.gif) -->

## The business problem
Subscription companies lose customers every month, and winning new ones costs far
more than keeping existing ones. If a retention team knows *in advance* who is at
risk and why, it can step in with the right offer before the customer leaves.

## Results
Measured on 1,409 customers the model never saw during training:

| Metric | Value |
|---|---|
| ROC-AUC | 0.84 |
| Churners caught (recall) | 91% |
| Flags that were real churners (precision) | 44% |
| Estimated cost vs. default 0.5 cut-off | **$56,040 → $35,760 (36% lower)** |

The decision threshold was tuned to minimize cost, assuming a missed churner costs
$300 and a retention offer costs $60. These figures are illustrative; a real company
would substitute its own.

## Features
- **Risk gauge**: churn probability for any customer you describe
- **Explanations**: SHAP shows which factors raise or lower each customer's risk
- **What-if simulator**: compares offers (contract upgrade, tech support, discount...)
- **Batch scoring**: upload a customer list, get a ranked call list as CSV
- **Adjustable threshold**: match the number of flagged customers to the team's budget

![Batch scoring](reports/figures/app_list.png)

## How it works
```
raw CSV → clean (data.py) → one-hot encode + scale (features.py)
        → logistic regression (train_final.py) → saved model (.joblib)
        → Streamlit app (app/app.py) + SHAP explanations (predict.py)
```

Key decisions:
- **Logistic regression over XGBoost**: both scored ROC-AUC ≈ 0.85 in cross-validation,
  so I chose the simpler model, which is faster and easier to explain.
- **Threshold tuning**: the default 0.5 cut-off caught only ~55% of churners;
  a cost-based threshold catches ~91%.
- **No data leakage**: all preprocessing lives inside a scikit-learn Pipeline, and
  the threshold was chosen on training data only.

![Feature importance](reports/figures/shap_summary.png)

## Tech stack
Python · pandas · scikit-learn · XGBoost · SHAP · Plotly · Streamlit · joblib

## Run it locally
```bash
git clone https://github.com/poojitharddy22-art/churn-predictor.git
cd churn-predictor
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```
The trained model is included. To retrain from scratch, download the
[IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)
into `data/raw/telco_churn.csv`, then run `python src/train_final.py`.

## Project structure
```
├── app/app.py            Streamlit web app
├── src/
│   ├── data.py           loading and cleaning
│   ├── features.py       encoding and scaling
│   ├── evaluate.py       model comparison and threshold tuning
│   ├── explain.py        SHAP charts
│   ├── train_final.py    trains and saves the final model
│   └── predict.py        scoring and explanation helpers
├── notebooks/            exploratory analysis
├── models/               saved model
└── reports/figures/      charts used in this README
```

## Limitations
- The model finds **correlations, not causes**. For example, it predicts a 10% discount
  slightly *raises* risk, because cheaper plans in the data belong to different kinds of
  customers. Offers should be tested with a real experiment before rollout.
- One public dataset from one company; results may not transfer elsewhere.
- Cost figures are assumptions.

## What I learned
This was my first end-to-end machine learning project, and a few things surprised me:

- **Accuracy can lie.** A model that predicts "nobody leaves" scores 74% accuracy and
  catches zero churners. Learning to look at precision and recall instead changed how I
  judge every model.
- **Data is messier than it looks.** `TotalCharges` loaded as text because 11 new
  customers had a blank space instead of a number. Small issues like this can quietly
  break a model if you don't explore the data first.
- **The simpler model was the right choice.** XGBoost and logistic regression scored
  almost the same, so I picked the one I could actually explain to a manager.
- **Choosing the cut-off mattered more than choosing the model.** Lowering the threshold
  from 0.5 to 0.15 caught far more churners and cut the estimated cost by about 36%. I
  had to think about it as a business trade-off, not just a math problem.
- **Real users will try things the data never had.** While testing the app, I noticed it
  let me pick "Fiber optic" internet with "No internet service" add-ons, an impossible
  customer. I added input checks so the app only accepts combinations that can exist.
- **A model isn't useful until someone can use it.** Building the Streamlit app, with
  explanations and what-if offers, taught me to think about the person on the other side
  of the screen.

## Author
**Poojitha Reddy**: aspiring AI/ML engineer, learning by building practical projects.
[GitHub](https://github.com/poojitharddy22-art) · 