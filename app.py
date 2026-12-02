import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
APP_AUTHOR = os.getenv("APP_AUTHOR", "Your Name")
FEATURES = [
    "Age",
    "Sex",
    "Job",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Credit amount",
    "Duration",
]

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_model_assets():
    model = joblib.load(BASE_DIR / "random_forest_credit_model.pkl")
    target_encoder = joblib.load(BASE_DIR / "target_encoder.pkl")
    encoders = {
        column: joblib.load(BASE_DIR / f"{column}_encoder.pkl")
        for column in ["Sex", "Housing", "Saving accounts", "Checking account"]
    }
    return model, target_encoder, encoders


@st.cache_data
def load_dataset():
    return pd.read_csv(BASE_DIR / "german_credit_data.csv")


model, target_encoder, encoders = load_model_assets()
dataset = load_dataset()

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    .eyebrow {
        color: #0f766e;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e6ebf2;
        padding: 1rem 1.1rem;
        border-radius: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">Credit Risk • Machine Learning</div>', unsafe_allow_html=True)
st.title("Credit Risk Prediction")
st.caption(f"An interactive credit-risk demo built by **{APP_AUTHOR}**")
st.write(
    "Explore the dataset, enter an applicant profile, and see how a Random Forest "
    "model classifies the risk."
)

assessment_tab, insights_tab = st.tabs(["Risk assessment", "Model insights"])

with assessment_tab:
    st.subheader("Applicant profile")
    st.write("Enter the applicant details below to generate a prediction.")

    with st.form("risk_assessment"):
        first_column, second_column = st.columns(2)
        with first_column:
            age = st.number_input("Age", min_value=18, max_value=80, value=35)
            sex = st.selectbox("Sex", encoders["Sex"].classes_.tolist(), index=1)
            job = st.selectbox("Job level", [0, 1, 2, 3], index=2)
            housing = st.selectbox(
                "Housing", encoders["Housing"].classes_.tolist(), index=1
            )
        with second_column:
            saving_account = st.selectbox(
                "Saving accounts",
                encoders["Saving accounts"].classes_.tolist(),
                index=0,
            )
            checking_account = st.selectbox(
                "Checking account",
                encoders["Checking account"].classes_.tolist(),
                index=1,
            )
            credit_amount = st.number_input(
                "Credit amount", min_value=0, max_value=100000, value=3000, step=100
            )
            duration = st.number_input(
                "Duration (months)", min_value=1, max_value=120, value=24
            )

        submitted = st.form_submit_button(
            "Assess credit risk", type="primary", use_container_width=True
        )

    if submitted:
        applicant = pd.DataFrame(
            [
                {
                    "Age": age,
                    "Sex": encoders["Sex"].transform([sex])[0],
                    "Job": job,
                    "Housing": encoders["Housing"].transform([housing])[0],
                    "Saving accounts": encoders["Saving accounts"].transform(
                        [saving_account]
                    )[0],
                    "Checking account": encoders["Checking account"].transform(
                        [checking_account]
                    )[0],
                    "Credit amount": credit_amount,
                    "Duration": duration,
                }
            ],
            columns=FEATURES,
        )
        prediction = model.predict(applicant)[0]
        predicted_risk = str(target_encoder.inverse_transform([prediction])[0]).title()
        probabilities = model.predict_proba(applicant)[0]
        confidence = float(max(probabilities))

        st.session_state["risk_result"] = {
            "risk": predicted_risk,
            "confidence": confidence,
            "applicant": applicant,
            "values": {
                "Age": age,
                "Sex": sex,
                "Job": job,
                "Housing": housing,
                "Saving accounts": saving_account,
                "Checking account": checking_account,
                "Credit amount": credit_amount,
                "Duration": duration,
            },
        }

    result = st.session_state.get("risk_result")
    if result:
        st.divider()
        result_column, confidence_column = st.columns([1, 2])
        with result_column:
            if result["risk"].lower() == "good":
                st.success(f"Predicted risk: **{result['risk']}**")
            else:
                st.warning(f"Predicted risk: **{result['risk']}**")
        with confidence_column:
            st.metric("Model confidence", f"{result['confidence']:.1%}")
            st.progress(result["confidence"])
        st.caption(
            "Confidence is the model's uncalibrated estimate for its predicted class; "
            "it is not a lending decision or a guarantee."
        )

        report = {
            **result["values"],
            "Predicted risk": result["risk"],
            "Model confidence": f"{result['confidence']:.1%}",
        }
        st.download_button(
            "Download assessment",
            data=pd.DataFrame([report]).to_csv(index=False),
            file_name="credit_risk_assessment.csv",
            mime="text/csv",
        )

with insights_tab:
    st.subheader("Dataset at a glance")
    good_count = int((dataset["Risk"] == "good").sum())
    bad_count = int((dataset["Risk"] == "bad").sum())
    total_count = len(dataset)

    metric_columns = st.columns(3)
    metric_columns[0].metric("Applicants", f"{total_count:,}")
    metric_columns[1].metric("Good risk", f"{good_count:,}", f"{good_count / total_count:.0%}")
    metric_columns[2].metric("Bad risk", f"{bad_count:,}", f"{bad_count / total_count:.0%}")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("#### Risk class balance")
        risk_counts = (
            dataset["Risk"]
            .value_counts()
            .reindex(["good", "bad"], fill_value=0)
            .rename_axis("Risk")
            .reset_index(name="Applicants")
        )
        st.bar_chart(risk_counts, x="Risk", y="Applicants", color="#0f766e")

    with chart_columns[1]:
        st.markdown("#### Average credit amount by risk")
        average_amount = (
            dataset.groupby("Risk")["Credit amount"]
            .mean()
            .reindex(["good", "bad"])
            .rename("Average credit amount")
            .reset_index()
        )
        st.bar_chart(
            average_amount,
            x="Risk",
            y="Average credit amount",
            color="#4f46e5",
        )

    st.markdown("#### What influenced the model?")
    feature_importance = (
        pd.DataFrame(
            {
                "Feature": model.feature_names_in_,
                "Importance": model.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .set_index("Feature")
    )
    st.bar_chart(feature_importance, horizontal=True, color="#0f766e")
    st.caption(
        "Feature importance shows how much each input contributed to the fitted "
        "Random Forest; it does not explain an individual prediction."
    )

st.divider()
st.caption(
    "Educational demonstration using the German Credit dataset. "
    "Not intended for real-world lending decisions."
)
