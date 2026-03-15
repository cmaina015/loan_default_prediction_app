import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from streamlit_option_menu import option_menu

API_URL = "http://127.0.0.1:8000/predict"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "loan_data.csv"

st.set_page_config(
    page_title="Loan Default Prediction System",
    page_icon="💳",
    layout="wide"
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    html, body, [class*="css"] {
        font-size: 18px;
    }

    h1 {
        font-size: 40px !important;
        font-weight: 700 !important;
        margin-bottom: 0.2rem !important;
    }

    h2 {
        font-size: 30px !important;
        font-weight: 700 !important;
    }

    h3 {
        font-size: 24px !important;
        font-weight: 600 !important;
    }

    p, li, div {
        font-size: 18px !important;
    }

    .stMetric {
        font-size: 20px;
    }

    .stProgress > div > div > div > div {
        background-color: #b91c1c;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    .sidebar-footer {
        font-size: 14px !important;
        color: #d1d5db !important;
        text-align: center;
        margin-top: 1rem;
    }

    .section-subtext {
        color: #4b5563;
        font-size: 17px !important;
        margin-bottom: 1rem;
    }

    .small-muted {
        color: #6b7280;
        font-size: 15px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def get_risk_band(prob_default):
    if prob_default is None:
        return "Unknown", "#6B7280"
    if prob_default < 0.30:
        return "Low Risk", "#16A34A"
    elif prob_default < 0.60:
        return "Medium Risk", "#F59E0B"
    return "High Risk", "#DC2626"


def explain_prediction(payload, result):
    reasons = []

    if payload["credit_score"] < 600:
        reasons.append("Low credit score increases the likelihood of default.")

    if payload["loan_percent_income"] > 0.30:
        reasons.append("The loan consumes a high share of the applicant's income.")

    if payload["previous_loan_defaults_on_file"] == "Yes":
        reasons.append("Previous loan defaults are a strong negative signal.")

    if payload["person_income"] < 30000:
        reasons.append("Lower income may reduce repayment ability.")

    if payload["loan_int_rate"] > 15:
        reasons.append("A high interest rate raises the repayment burden.")

    if payload["person_emp_exp"] < 2:
        reasons.append("Short employment experience may suggest less stable income.")

    if payload["credit_score"] >= 700:
        reasons.append("Strong credit score supports lower default risk.")

    if payload["loan_percent_income"] <= 0.20:
        reasons.append("The loan share of income appears manageable.")

    if payload["previous_loan_defaults_on_file"] == "No":
        reasons.append("No previous defaults support lower risk.")

    if payload["person_income"] >= 50000:
        reasons.append("Stronger income supports repayment capacity.")

    if not reasons:
        reasons.append("The result is driven by the combined effect of all applicant and loan characteristics.")

    summary = f"The model predicts **{result['label']}**.\n\n"
    summary += "### Main explanation\n"
    for reason in reasons:
        summary += f"- {reason}\n"

    if result["probability_default"] is not None:
        summary += f"\n### Estimated default probability\n**{result['probability_default']:.2%}**"

    return summary


def risk_gauge(prob_default):
    if prob_default is None:
        return None

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_default * 100,
            title={"text": "Default Probability (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#991B1B"},
                "steps": [
                    {"range": [0, 30], "color": "#BBF7D0"},
                    {"range": [30, 60], "color": "#FDE68A"},
                    {"range": [60, 100], "color": "#FCA5A5"},
                ],
            },
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    fig.update_traces(gauge={"bgcolor": "#0f172a"})
    return fig


def styled_badge(text, color):
    return f"""
    <div style="
        display:inline-block;
        padding:10px 18px;
        border-radius:999px;
        font-weight:700;
        font-size:16px;
        letter-spacing:0.4px;
        color:white;
        background-color:{color};
        margin-top:10px;
        margin-bottom:10px;
    ">
        {text}
    </div>
    """


def metric_card(title, value, subtitle=""):
    return f"""
    <div style="
        background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
        padding:22px;
        border-radius:18px;
        color:white;
        box-shadow:0 8px 24px rgba(0,0,0,0.12);
        min-height:130px;
        border: 1px solid rgba(255,255,255,0.06);
    ">
        <div style="font-size:16px; color:#9CA3AF;">{title}</div>
        <div style="font-size:36px; font-weight:700; margin-top:8px;">
            {value}
        </div>
        <div style="font-size:14px; color:#D1D5DB; margin-top:6px;">
            {subtitle}
        </div>
    </div>
    """


if "latest_payload" not in st.session_state:
    st.session_state.latest_payload = None

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


df = load_data()

with st.sidebar:
    st.markdown("## 🏦 Loan Risk System")

    page = option_menu(
        menu_title=None,
        options=[
            "Dashboard",
            "Prediction",
            "Prediction Explanation",
            "EDA"
        ],
        icons=[
            "bar-chart-line-fill",
            "credit-card-2-front-fill",
            "file-earmark-text-fill",
            "pie-chart-fill"
        ],
        menu_icon="bank2",
        default_index=0,
        styles={
            "container": {
                "padding": "0!important",
                "background-color": "transparent",
            },
            "icon": {"color": "#FBBF24", "font-size": "18px"},
            "nav-link": {
                "font-size": "17px",
                "text-align": "left",
                "margin": "6px 0px",
                "padding": "10px 12px",
                "border-radius": "10px",
                "--hover-color": "rgba(255,255,255,0.10)",
            },
            "nav-link-selected": {
                "background-color": "#2563EB",
                "color": "white",
                "font-weight": "600",
            },
        }
    )

    st.markdown("---")
    st.markdown(
        """
        <div class="sidebar-footer">
            Machine Learning Deployment Project
        </div>
        """,
        unsafe_allow_html=True
    )


if page == "Dashboard":
    st.title("📊 Dashboard")
    st.markdown(
        '<div class="section-subtext">Overview of the loan default prediction system.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("Model", "XGBoost", "Tuned production model"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Rows", f"{df.shape[0]:,}", "Dataset size"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Raw Features", "13", "User-provided inputs"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("Engineered Features", "7", "Derived in pipeline"), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## Project Summary")
    st.write(
        """
        This application predicts whether a loan applicant is likely to default using
        demographic, financial, credit, and loan-related variables. The backend uses a saved
        machine learning pipeline, while the frontend provides prediction, interpretation,
        and exploratory analysis.
        """
    )

    st.markdown("---")
    st.markdown("## Loan Status Distribution")
    target_counts = df["loan_status"].value_counts().reset_index()
    target_counts.columns = ["loan_status", "count"]
    target_counts["loan_status"] = target_counts["loan_status"].map({0: "Non-Default", 1: "Default"})

    fig = px.pie(
        target_counts,
        names="loan_status",
        values="count",
        title="Loan Status Distribution",
        hole=0.45
    )
    fig.update_layout(margin=dict(t=50, b=20, l=20, r=20))
    st.plotly_chart(fig, use_container_width=True)


elif page == "Prediction":
    st.title("💳 Prediction")
    st.markdown(
        '<div class="section-subtext">Enter applicant details below to predict default risk.</div>',
        unsafe_allow_html=True
    )

    with st.form("loan_default_form"):
        col1, col2 = st.columns(2)

        with col1:
            person_age = st.number_input("Person Age", min_value=18, max_value=100, value=30, step=1)
            person_gender = st.selectbox("Gender", sorted(df["person_gender"].dropna().unique().tolist()))
            person_education = st.selectbox("Education Level", sorted(df["person_education"].dropna().unique().tolist()))
            person_income = st.number_input("Annual Income", min_value=0.0, value=50000.0, step=1000.0)
            person_emp_exp = st.number_input("Employment Experience (Years)", min_value=0.0, value=5.0, step=1.0)
            person_home_ownership = st.selectbox(
                "Home Ownership",
                sorted(df["person_home_ownership"].dropna().unique().tolist())
            )

        with col2:
            loan_amnt = st.number_input("Loan Amount", min_value=0.0, value=10000.0, step=500.0)
            loan_intent = st.selectbox("Loan Intent", sorted(df["loan_intent"].dropna().unique().tolist()))
            loan_int_rate = st.number_input("Loan Interest Rate", min_value=0.0, value=12.5, step=0.1)
            loan_percent_income = st.number_input("Loan Percent Income", min_value=0.0, value=0.2, step=0.01)
            cb_person_cred_hist_length = st.number_input("Credit History Length", min_value=0.0, value=5.0, step=1.0)
            credit_score = st.number_input("Credit Score", min_value=0, max_value=1000, value=650, step=1)
            previous_loan_defaults_on_file = st.selectbox(
                "Previous Loan Defaults on File",
                sorted(df["previous_loan_defaults_on_file"].dropna().unique().tolist())
            )

        submitted = st.form_submit_button("Predict")

    if submitted:
        payload = {
            "person_age": person_age,
            "person_gender": person_gender,
            "person_education": person_education,
            "person_income": person_income,
            "person_emp_exp": person_emp_exp,
            "person_home_ownership": person_home_ownership,
            "loan_amnt": loan_amnt,
            "loan_intent": loan_intent,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
            "credit_score": int(credit_score),
            "previous_loan_defaults_on_file": previous_loan_defaults_on_file
        }

        try:
            response = requests.post(API_URL, json=payload, timeout=30)

            if response.status_code == 200:
                result = response.json()
                st.session_state.latest_payload = payload
                st.session_state.latest_result = result

                prob_default = result.get("probability_default")
                risk_band, risk_color = get_risk_band(prob_default)
                confidence = abs(prob_default - 0.5) * 2 if prob_default is not None else None

                st.success("Prediction completed successfully.")

                col1, col2, col3 = st.columns([1, 1, 1.2])

                with col1:
                    st.markdown(metric_card("Prediction", result["label"], "Model decision"), unsafe_allow_html=True)

                with col2:
                    class_text = "1" if result["prediction"] == 1 else "0"
                    st.markdown(
                        metric_card("Predicted Class", class_text, "1 = default, 0 = non-default"),
                        unsafe_allow_html=True
                    )

                with col3:
                    st.markdown(
                        metric_card(
                            "Probability of Default",
                            f"{prob_default:.2%}" if prob_default is not None else "N/A",
                            "Estimated risk level"
                        ),
                        unsafe_allow_html=True
                    )

                st.markdown(styled_badge(risk_band, risk_color), unsafe_allow_html=True)

                if confidence is not None:
                    st.markdown(f"**Model confidence:** {confidence:.2%}")

                if prob_default is not None:
                    st.progress(min(max(float(prob_default), 0.0), 1.0))
                    fig = risk_gauge(prob_default)
                    st.plotly_chart(fig, use_container_width=True)

                if result["prediction"] == 1:
                    st.error("This applicant is likely to default.")
                else:
                    st.info("This applicant is unlikely to default.")

                with st.expander("View API Response"):
                    st.json(result)

            else:
                st.error(f"API Error {response.status_code}: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the FastAPI backend. Make sure the API is running on http://127.0.0.1:8000")
        except requests.exceptions.Timeout:
            st.error("The request timed out. Please try again.")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")


elif page == "Prediction Explanation":
    st.title("🧠 Prediction Explanation")
    st.markdown(
        '<div class="section-subtext">This section explains the latest prediction using model features and business interpretation.</div>',
        unsafe_allow_html=True
    )

    if st.session_state.latest_payload is None or st.session_state.latest_result is None:
        st.warning("No prediction has been made yet. Please go to Prediction first.")
    else:
        explanation = explain_prediction(
            st.session_state.latest_payload,
            st.session_state.latest_result
        )

        st.markdown("### Model Interpretation")
        st.markdown(explanation)

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("## Latest Applicant Input")
            st.json(st.session_state.latest_payload)

        with col2:
            st.markdown("## Latest Prediction Result")
            st.json(st.session_state.latest_result)


elif page == "EDA":
    st.title("📈 Exploratory Data Analysis")
    st.markdown(
        '<div class="section-subtext">Interactive charts and quick dataset views from the training data.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Rows", f"{df.shape[0]:,}")
    with c2:
        st.metric("Columns", f"{df.shape[1]:,}")
    with c3:
        st.metric("Default Rate", f"{df['loan_status'].mean():.2%}")

    st.markdown("---")
    st.markdown("## Sample Data")
    st.dataframe(df.head(), use_container_width=True)

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(["Target", "Income & Loan", "Credit", "Categories"])

    with tab1:
        status_map = {0: "Non-Default", 1: "Default"}
        tmp = df.copy()
        tmp["loan_status_label"] = tmp["loan_status"].map(status_map)

        fig = px.histogram(
            tmp,
            x="loan_status_label",
            color="loan_status_label",
            title="Distribution of Loan Status"
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = px.scatter(
            df,
            x="person_income",
            y="loan_amnt",
            color=df["loan_status"].map({0: "Non-Default", 1: "Default"}),
            title="Income vs Loan Amount",
            hover_data=["loan_int_rate", "credit_score", "loan_intent"]
        )
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.histogram(
            df,
            x="loan_percent_income",
            color=df["loan_status"].map({0: "Non-Default", 1: "Default"}),
            nbins=30,
            barmode="overlay",
            title="Loan Percent Income by Loan Status"
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig = px.box(
            df,
            x=df["loan_status"].map({0: "Non-Default", 1: "Default"}),
            y="credit_score",
            color=df["loan_status"].map({0: "Non-Default", 1: "Default"}),
            title="Credit Score by Loan Status"
        )
        fig.update_xaxes(title="Loan Status")
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.scatter(
            df,
            x="cb_person_cred_hist_length",
            y="credit_score",
            color=df["loan_status"].map({0: "Non-Default", 1: "Default"}),
            title="Credit History Length vs Credit Score"
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        cat_col = st.selectbox(
            "Choose a categorical variable",
            [
                "person_gender",
                "person_education",
                "person_home_ownership",
                "loan_intent",
                "previous_loan_defaults_on_file"
            ]
        )

        chart_df = (
            df.groupby([cat_col, "loan_status"])
            .size()
            .reset_index(name="count")
        )
        chart_df["loan_status"] = chart_df["loan_status"].map({0: "Non-Default", 1: "Default"})

        fig = px.bar(
            chart_df,
            x=cat_col,
            y="count",
            color="loan_status",
            barmode="group",
            title=f"{cat_col} by Loan Status"
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown(
    """
    <center class="small-muted">
        Loan Default Prediction System<br>
        Machine Learning Deployment Project
    </center>
    """,
    unsafe_allow_html=True
)