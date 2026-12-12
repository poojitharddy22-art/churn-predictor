"""Streamlit app: colorful, interactive churn risk explorer."""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Let the app import our code from src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from predict import explain, load_bundle, pretty, score, score_batch  # noqa: E402

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

# ---------------------------------------------------------------- custom styling
# Streamlit lets us inject a little CSS to style the page beyond the theme.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&display=swap');
.hero {
    background: #1D2B45;
    background-image: radial-gradient(rgba(255,255,255,0.06) 1px, transparent 1px);
    background-size: 18px 18px;           /* faint dot grid, like graph paper */
    padding: 1.8rem 2.2rem 1.2rem 2.2rem; border-radius: 14px; margin-bottom: 1.2rem;
    display: flex; justify-content: space-between; align-items: center; gap: 2rem;
}
.hero .eyebrow { color: #F2CC8F; font-size: .8rem; letter-spacing: .18em; text-transform: uppercase; }
.hero h1 {
    font-family: 'Fraunces', Georgia, serif; color: #FAF7F2;
    margin: .2rem 0 .3rem 0; font-size: 2.4rem; font-weight: 600;
}
.hero p  { color: #C9D1E0; margin: 0; font-size: 1.02rem; max-width: 34rem; }
.hero svg { flex-shrink: 0; }
.card {
    background: white; border-radius: 12px; padding: 1rem 1.2rem;
    border-top: 4px solid var(--accent, #3D405B);
    box-shadow: 0 1px 3px rgba(29, 43, 69, 0.08);
}
.card .label { color: #6B7280; font-size: 0.8rem; text-transform: uppercase; letter-spacing: .08em; }
.card .value { font-family: 'Fraunces', Georgia, serif; font-size: 2rem; color: #1D2B45; }
h2, h3 { font-family: 'Fraunces', Georgia, serif !important; }
div[data-testid="stTabs"] button { font-size: 1.05rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


def people_svg(n: int = 20, leaving_every: int = 4) -> str:
    """Draw a crowd of little customer icons; every 4th one (about the real
    26% churn rate) is coral, faded and drifting out of line."""
    shapes = []
    for i in range(n):
        col, rowi = i % 10, i // 10
        x, y = 18 + col * 30, 22 + rowi * 46
        leaving = (i % leaving_every == leaving_every - 1)
        color = "#E07A5F" if leaving else "#81B29A"
        dx, dy = (10, -6) if leaving else (0, 0)
        op = 0.75 if leaving else 1
        shapes.append(
            f'<g transform="translate({x + dx},{y + dy})" opacity="{op}">'
            f'<circle cx="0" cy="0" r="6" fill="{color}"/>'
            f'<path d="M-9,22 Q0,6 9,22 Z" fill="{color}"/></g>'
        )
        if leaving:  # a little motion trail
            shapes.append(f'<path d="M{x - 8},{y + 4} h8 M{x - 10},{y + 10} h8" '
                          f'stroke="#E07A5F" stroke-width="1.5" opacity=".5"/>')
    return (f'<svg width="320" height="100" viewBox="0 0 320 100" '
            f'aria-label="About one in four customers leaving">{"".join(shapes)}</svg>')


def card(label: str, value: str, accent: str = "#3D405B"):
    """A small colored KPI card."""
    st.markdown(
        f'<div class="card" style="--accent:{accent}">'
        f'<div class="label">{label}</div><div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def risk_color(p: float, threshold: float) -> str:
    if p >= max(threshold * 2, 0.5):
        return "#E07A5F"   # red: high
    if p >= threshold:
        return "#E9B872"   # amber: at risk
    return "#81B29A"       # green: low


def label(name: str, row: pd.DataFrame) -> str:
    """Readable bar label. For yes/no columns made by one-hot encoding,
    say 'not X' when the customer does NOT have that option."""
    if "_" in name:
        col, value = name.split("_", 1)
        if col in row.columns and str(row.iloc[0][col]) != value:
            return f"{col}: not {value}"
    return pretty(name)


def gauge(p: float, threshold: float) -> go.Figure:
    """A speedometer-style risk gauge."""
    fig = go.Figure(go.Indicator(
        mode="gauge",  # draw the arc only; we add the number ourselves below
        value=p * 100,
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%"},
            "bar": {"color": risk_color(p, threshold), "thickness": 0.3},
            "steps": [
                {"range": [0, threshold * 100], "color": "#E3EFE7"},
                {"range": [threshold * 100, 50], "color": "#FBF0DC"},
                {"range": [50, 100], "color": "#F8E1DA"},
            ],
            "threshold": {"line": {"color": "#3D405B", "width": 4}, "value": threshold * 100},
        },
    ))
    # Our own label, pinned to the horizontal center of the chart
    fig.add_annotation(
        x=0.5, y=0.12, xref="paper", yref="paper",
        text=f"{p:.0%}", showarrow=False,
        font={"size": 46, "color": "#1D2B45"},
    )
    fig.update_layout(height=300, margin=dict(l=35, r=35, t=20, b=30),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig

@st.cache_resource  # load the model once, not on every click
def get_bundle():
    return load_bundle()


bundle = get_bundle()
opts, ranges = bundle["options"], bundle["ranges"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Flag customers at or above this risk",
        0.05, 0.90, float(bundle["threshold"]), 0.05,
        help="Lower = catch more churners but flag more customers. "
             f"The default ({bundle['threshold']:.0%}) was tuned to balance business costs.",
    )
    st.divider()
    m = bundle["metrics"]
    st.subheader("📊 Model report card")
    st.write(f"**ROC-AUC:** {m['auc']:.3f}")
    st.write(f"**Recall:** {m['recall']:.0%} of churners caught")
    st.write(f"**Precision:** {m['precision']:.0%} of flags correct")
    st.write(f"**Cost saved vs. default:** ${m['cost_default'] - m['cost_tuned']:,}")
    st.caption("Measured on 1,409 customers the model never saw during training.")

st.markdown(
    '<div class="hero"><div>'
    '<div class="eyebrow">Retention analytics</div>'
    '<h1>Customer Churn Predictor</h1>'
    '<p>Roughly one in four customers walks away. Spot them early, see why, '
    'and test which offer would keep them.</p></div>'
    f'{people_svg()}</div>',
    unsafe_allow_html=True,
)

tab_one, tab_batch = st.tabs(["🧍 Single customer", "📂 Customer list"])

# ================================================================ single customer
with tab_one:
    with st.expander("✏️ Customer details", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**💳 Account**")
            tenure = st.slider("Tenure (months)", 0, 72, 3)
            monthly = st.slider("Monthly charges ($)", int(ranges["MonthlyCharges"][0]),
                                int(ranges["MonthlyCharges"][1]) + 1, 80)
            contract = st.radio("Contract", opts["Contract"], horizontal=True)
            payment = st.selectbox("Payment method", opts["PaymentMethod"])
            paperless = st.radio("Paperless billing", opts["PaperlessBilling"], horizontal=True)
        with c2:
            st.markdown("**🌐 Internet & add-ons**")
            internet = st.radio("Internet service", opts["InternetService"], index=1, horizontal=True)
            # Add-ons only make sense with internet: lock them when there is none
            if internet == "No":
                addon_opts = ["No internet service"]
                st.caption("No internet, so no add-ons.")
            else:
                addon_opts = ["No", "Yes"]
            security = st.selectbox("Online security", addon_opts)
            backup = st.selectbox("Online backup", addon_opts)
            protection = st.selectbox("Device protection", addon_opts)
            support = st.selectbox("Tech support", addon_opts)
        with c3:
            st.markdown("**📺 Services & household**")
            tv = st.selectbox("Streaming TV", opts["StreamingTV"])
            movies = st.selectbox("Streaming movies", opts["StreamingMovies"])
            phone = st.radio("Phone service", opts["PhoneService"], index=1, horizontal=True)
            line_opts = ["No phone service"] if phone == "No" else ["No", "Yes"]
            lines = st.selectbox("Multiple lines", line_opts)
            senior = st.toggle("Senior citizen")
            partner = st.radio("Partner", opts["Partner"], horizontal=True)
            dependents = st.radio("Dependents", opts["Dependents"], horizontal=True)
            gender = st.radio("Gender", opts["gender"], horizontal=True)

    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": int(senior),
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(tenure * monthly),  # estimate: months x monthly price
    }])
    prob = float(score(bundle, row)[0])

    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("🎯 Churn risk")
        st.plotly_chart(gauge(prob, threshold), width="stretch")
        if prob >= threshold:
            st.error(f"⚠️ **At risk** (above the {threshold:.0%} line). Consider a retention offer.")
        else:
            st.success(f"✅ **Low risk** (below the {threshold:.0%} line). No action needed.")

    with right:
        st.subheader("🔍 Why this prediction?")
        impact = explain(bundle, row).head(8)
        chart = pd.DataFrame({
            "feature": [label(n, row) for n in impact.index],
            "push": impact.values,
            "direction": ["Raises risk" if v > 0 else "Lowers risk" for v in impact.values],
        })
        fig = px.bar(
            chart, x="push", y="feature", color="direction", orientation="h",
            color_discrete_map={"Raises risk": "#E07A5F", "Lowers risk": "#81B29A"},
            hover_data={"push": ":.2f", "direction": False},
        )
        fig.update_layout(
            height=340, yaxis={"categoryorder": "total ascending", "title": ""},
            xaxis_title="← lowers churn risk      raises churn risk →",
            legend_title="", margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------ what-if simulator
    st.subheader("🧪 What-if: which offer would keep this customer?")
    st.caption("Each card shows the new risk if we made just that one change.")
    offers = {
        "📝 One-year contract": {"Contract": "One year"},
        "📝 Two-year contract": {"Contract": "Two year"},
        "🛡️ Free online security": {"OnlineSecurity": "Yes"},
        "🧑‍🔧 Free tech support": {"TechSupport": "Yes"},
        "💸 10% discount": {"MonthlyCharges": monthly * 0.9,
                            "TotalCharges": tenure * monthly * 0.9},
        "🏦 Auto-pay (credit card)": {"PaymentMethod": "Credit card (automatic)"},
    }
    results = []
    for name, change in offers.items():
        if all(row.iloc[0][k] == v for k, v in change.items()):
            continue  # customer already has this
        if internet == "No" and any(k in ("OnlineSecurity", "TechSupport") for k in change):
            continue  # add-ons need internet
        trial = row.copy()
        for k, v in change.items():
            trial[k] = v
        results.append((name, float(score(bundle, trial)[0])))

    if results:
        results.sort(key=lambda r: r[1])
        cols = st.columns(len(results))
        for col, (name, p) in zip(cols, results):
            with col:
                st.metric(name, f"{p:.0%}", delta=f"{(p - prob) * 100:+.0f} pts",
                          delta_color="inverse")
        best_name, best_p = results[0]
        if best_p < prob:
            st.info(f"💡 Best single offer: **{best_name}**, which cuts risk from "
                    f"{prob:.0%} to {best_p:.0%}.")
    else:
        st.info("This customer already has every offer we model.")
    st.caption("What-if numbers show what the model predicts, not proof that an offer causes "
               "customers to stay. Test offers with a real experiment before rolling them out.")

# ================================================================ batch
with tab_batch:
    st.subheader("📂 Score a whole customer list")
    file = st.file_uploader("Upload a CSV with the Telco columns", type="csv")
    sample_path = ROOT / "data" / "sample_customers.csv"
    use_sample = sample_path.exists() and st.button("✨ Or try it with the sample dataset")
    if use_sample:
        st.session_state["use_sample"] = True  # remember across reruns

    data = None
    if file is not None:
        data = pd.read_csv(file)
    elif st.session_state.get("use_sample") and sample_path.exists():
        data = pd.read_csv(sample_path)

    if data is not None:
        missing = [c for c in bundle["columns"] if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            result = score_batch(bundle, data, threshold)
            n_risk = int(result["at_risk"].sum())

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                card("Customers", f"{len(result):,}", "#3D405B")
            with k2:
                card("Flagged at risk", f"{n_risk:,}", "#E07A5F")
            with k3:
                card("Share flagged", f"{n_risk / len(result):.0%}", "#E9B872")
            with k4:
                card("Avg. risk", f"{result['churn_probability'].mean():.0%}", "#81B29A")

            st.write("")
            g1, g2 = st.columns([1.5, 1])
            with g1:
                hist = px.histogram(
                    result, x="churn_probability", nbins=40, color="at_risk",
                    color_discrete_map={True: "#E07A5F", False: "#81B29A"},
                    labels={"churn_probability": "Churn probability", "at_risk": "Flagged"},
                    title="Risk distribution",
                )
                hist.add_vline(x=threshold, line_dash="dash", line_color="#3D405B",
                               annotation_text="flag line")
                hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(hist, width="stretch")
            with g2:
                by_contract = (result.groupby("Contract")["churn_probability"]
                               .mean().reset_index())
                bar = px.bar(by_contract, x="Contract", y="churn_probability",
                             color="Contract", title="Average risk by contract",
                             color_discrete_sequence=["#E07A5F", "#E9B872", "#81B29A"],
                             labels={"churn_probability": "Avg. risk"})
                bar.update_layout(showlegend=False, yaxis_tickformat=".0%",
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(bar, width="stretch")

            st.subheader("🎯 Who should the retention team call?")
            f1, f2 = st.columns(2)
            with f1:
                top_n = st.slider("Show the top N riskiest customers", 10, 500, 50, 10)
            with f2:
                contracts = st.multiselect("Filter by contract", opts["Contract"],
                                           default=opts["Contract"])
            view = result[result["Contract"].isin(contracts)].head(top_n)
            first = [c for c in ["customerID", "churn_probability", "at_risk"] if c in view.columns]
            st.dataframe(
                view[first + [c for c in view.columns if c not in first]],
                width="stretch", hide_index=True,
                column_config={
                    "churn_probability": st.column_config.ProgressColumn(
                        "Churn risk", format="percent", min_value=0, max_value=1),
                    "at_risk": st.column_config.CheckboxColumn("Flagged"),
                },
            )
            st.download_button(
                "⬇️ Download this list as CSV",
                view.to_csv(index=False).encode("utf-8"),
                file_name="churn_call_list.csv", mime="text/csv",
            )
