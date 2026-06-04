# app.py

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Income Classification",
    page_icon="💼",
    layout="wide"
)


# ---------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f8fcff 0%, #ffffff 55%, #f7fbff 100%);
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    .hero-card {
        background: linear-gradient(135deg, #ffffff 0%, #eef8ff 100%);
        border-left: 6px solid #0b5cad;
        padding: 1.1rem 1.3rem;
        border-radius: 16px;
        box-shadow: 0 4px 16px rgba(11, 92, 173, 0.10);
        margin-top: 0.8rem;
        margin-bottom: 1.2rem;
    }

    .hero-title {
        font-size: 1.75rem;
        font-weight: 850;
        color: #062b4f;
        margin-bottom: 0.35rem;
    }

    .hero-subtitle {
        font-size: 0.95rem;
        color: #425b72;
        line-height: 1.5;
    }

    div[data-testid="stButton"] button {
        background-color: #062b4f !important;
        color: white !important;
        border: 1px solid #062b4f !important;
        border-radius: 10px !important;
        font-weight: 800 !important;
        padding: 0.7rem 1.25rem !important;
    }

    div[data-testid="stButton"] button:hover {
        background-color: #0b5cad !important;
        color: white !important;
        border: 1px solid #0b5cad !important;
    }

    .prediction-high {
        background: linear-gradient(135deg, #e8fff3 0%, #d8f5e7 100%);
        border-left: 7px solid #0ea66b;
        padding: 1.15rem 1.3rem;
        border-radius: 18px;
        box-shadow: 0 4px 18px rgba(14, 166, 107, 0.14);
    }

    .prediction-low {
        background: linear-gradient(135deg, #eef6ff 0%, #e3efff 100%);
        border-left: 7px solid #0b5cad;
        padding: 1.15rem 1.3rem;
        border-radius: 18px;
        box-shadow: 0 4px 18px rgba(11, 92, 173, 0.14);
    }

    .prediction-title {
        font-size: 1.05rem;
        color: #40596f;
        margin-bottom: 0.3rem;
    }

    .prediction-value {
        font-size: 2.2rem;
        font-weight: 900;
        margin-bottom: 0.3rem;
    }

    .footer-note {
        font-size: 0.85rem;
        color: #586b7c;
        border-top: 1px solid #e0e9f2;
        padding-top: 1rem;
        margin-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# Load model and preprocessing objects
# ---------------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load("artifacts/final_xgboost_model.pkl")
    preprocessing_objects = joblib.load("artifacts/preprocessing_objects.pkl")
    return model, preprocessing_objects


model, preprocessing_objects = load_artifacts()

feature_columns = preprocessing_objects["feature_columns"]

inverse_target_mapping = preprocessing_objects.get(
    "inverse_target_mapping",
    preprocessing_objects.get("inverse_mapping", {0: "<=50K", 1: ">50K"})
)


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def find_banner_path():
    possible_paths = [
        "assets/income classification img 2.png",
        "assets/income classification img 2.jpg",
        "assets/income classification img 2.jpeg",
        "assets/income classification img 2.webp",
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    return None


def get_education_label_map():
    return {
        "Preschool / very early education": 1,
        "1st to 4th grade": 2,
        "5th to 6th grade": 3,
        "7th to 8th grade": 4,
        "9th grade": 5,
        "10th grade": 6,
        "11th grade": 7,
        "12th grade": 8,
        "High school graduate": 9,
        "Some college": 10,
        "Associate degree - vocational": 11,
        "Associate degree - academic": 12,
        "Bachelors": 13,
        "Masters": 14,
        "Professional school": 15,
        "Doctorate": 16,
    }


def preprocess_user_input(input_data):
    input_df = pd.DataFrame([input_data])

    for col in ["workclass", "occupation", "native-country"]:
        input_df[col] = input_df[col].fillna("Unknown")

    input_df["capital-gain-log"] = np.log1p(input_df["capital-gain"])
    input_df["capital-loss-log"] = np.log1p(input_df["capital-loss"])

    input_df["native-country-group"] = np.where(
        input_df["native-country"] == "United-States",
        "United-States",
        np.where(input_df["native-country"] == "Unknown", "Unknown", "Other")
    )

    input_df = input_df.drop(
        columns=[
            "education",
            "fnlwgt",
            "native-country",
            "capital-gain",
            "capital-loss"
        ]
    )

    input_encoded = pd.get_dummies(input_df, drop_first=False, dtype=int)
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

    return input_encoded


def generate_insights(input_data, prediction_label, probability_high):
    insights = []

    if input_data["education-num"] >= 13:
        insights.append("Education level is a positive signal in the training data for higher-income classification.")
    elif input_data["education-num"] <= 9:
        insights.append("Lower education level may reduce the likelihood of a higher-income prediction.")

    if input_data["hours-per-week"] >= 45:
        insights.append("Working hours are above the standard 40-hour range, which may support a higher-income prediction.")
    elif input_data["hours-per-week"] < 35:
        insights.append("Lower working hours may reduce the model's confidence for the higher-income class.")

    if input_data["capital-gain"] > 0:
        insights.append("Positive capital gain is an important financial signal and may increase the chance of a higher-income prediction.")

    if input_data["occupation"] in ["Exec-managerial", "Prof-specialty", "Tech-support"]:
        insights.append("The selected occupation category was associated with higher-income patterns during EDA.")

    if input_data["workclass"] in ["Self-emp-inc", "Federal-gov", "Local-gov"]:
        insights.append("The selected workclass showed relatively higher >50K proportions in the training data.")

    if input_data["marital-status"] == "Married-civ-spouse":
        insights.append("This marital-status group had a higher >50K proportion in the dataset.")

    if prediction_label == ">50K" and probability_high >= 0.75:
        insights.append("The model shows strong confidence toward the higher-income class.")
    elif prediction_label == "<=50K" and probability_high <= 0.35:
        insights.append("The model shows stronger confidence toward the lower-income class.")
    else:
        insights.append("The prediction is moderate, so similar profiles may fall near the model's decision boundary.")

    return insights


# ---------------------------------------------------------
# Banner
# ---------------------------------------------------------

banner_path = find_banner_path()

if banner_path:
    st.image(banner_path, use_container_width=True)
else:
    st.warning("Banner image not found. Place it as: `assets/income classification img 2.png`")


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Income classification using machine learning</div>
        <div class="hero-subtitle">
            Predict whether a person's income level is likely to be 
            <b>&lt;=50K</b> or <b>&gt;50K</b> using personal, social, education, work, 
            country, and financial attributes. The final selected model is <b>XGBoost</b>.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# Input section
# ---------------------------------------------------------

st.markdown("## Enter prediction inputs")
st.caption("Inputs are grouped into meaningful business-friendly sections. Internal encoding fields are hidden.")

education_map = get_education_label_map()

section_1, section_2, section_3 = st.columns(3, gap="large")


with section_1:
    with st.container(border=True):
        st.markdown("### 👤 Personal and social profile")

        age = st.number_input(
            "Age",
            min_value=17,
            max_value=90,
            value=39,
            step=1
        )

        sex = st.selectbox(
            "Sex",
            ["Male", "Female"]
        )

        race = st.selectbox(
            "Race",
            ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]
        )

        marital_status = st.selectbox(
            "Marital status",
            [
                "Never-married",
                "Married-civ-spouse",
                "Divorced",
                "Married-spouse-absent",
                "Separated",
                "Married-AF-spouse",
                "Widowed"
            ]
        )

        relationship = st.selectbox(
            "Relationship",
            [
                "Not-in-family",
                "Husband",
                "Wife",
                "Own-child",
                "Unmarried",
                "Other-relative"
            ]
        )

        native_country = st.selectbox(
            "Native country",
            [
                "United-States",
                "India",
                "Mexico",
                "Philippines",
                "Germany",
                "Canada",
                "Cuba",
                "Other",
                "Unknown"
            ]
        )

        st.caption(
            "Native country is grouped internally into United States, Other, and Unknown."
        )


with section_2:
    with st.container(border=True):
        st.markdown("### 🎓 Education and work profile")

        education_label = st.selectbox(
            "Education level",
            options=list(education_map.keys()),
            index=list(education_map.values()).index(13)
        )
        education_num = education_map[education_label]

        workclass = st.selectbox(
            "Workclass",
            [
                "Private",
                "Self-emp-not-inc",
                "Self-emp-inc",
                "Federal-gov",
                "Local-gov",
                "State-gov",
                "Without-pay",
                "Never-worked",
                "Unknown"
            ]
        )

        occupation = st.selectbox(
            "Occupation",
            [
                "Adm-clerical",
                "Exec-managerial",
                "Handlers-cleaners",
                "Prof-specialty",
                "Other-service",
                "Sales",
                "Craft-repair",
                "Transport-moving",
                "Farming-fishing",
                "Machine-op-inspct",
                "Tech-support",
                "Protective-serv",
                "Priv-house-serv",
                "Armed-Forces",
                "Unknown"
            ]
        )

        hours_per_week = st.number_input(
            "Hours per week",
            min_value=1,
            max_value=99,
            value=40,
            step=1
        )


with section_3:
    with st.container(border=True):
        st.markdown("### 💰 Financial indicators")

        capital_gain = st.number_input(
            "Capital gain",
            min_value=0,
            max_value=99999,
            value=0,
            step=100
        )

        capital_loss = st.number_input(
            "Capital loss",
            min_value=0,
            max_value=4356,
            value=0,
            step=100
        )

        st.caption(
            "Capital gain and capital loss were highly skewed in the dataset, so log transformation is applied internally."
        )


# ---------------------------------------------------------
# Input preview
# ---------------------------------------------------------

user_input = {
    "age": age,
    "workclass": workclass,
    "fnlwgt": 0,
    "education": education_label,
    "education-num": education_num,
    "marital-status": marital_status,
    "occupation": occupation,
    "relationship": relationship,
    "race": race,
    "sex": sex,
    "capital-gain": capital_gain,
    "capital-loss": capital_loss,
    "hours-per-week": hours_per_week,
    "native-country": native_country
}

preview_df = pd.DataFrame(
    {
        "Feature group": [
            "Personal and social profile",
            "Personal and social profile",
            "Personal and social profile",
            "Personal and social profile",
            "Personal and social profile",
            "Personal and social profile",
            "Education and work profile",
            "Education and work profile",
            "Education and work profile",
            "Education and work profile",
            "Financial indicators",
            "Financial indicators"
        ],
        "Feature": [
            "Age",
            "Sex",
            "Race",
            "Marital status",
            "Relationship",
            "Native country",
            "Education level",
            "Workclass",
            "Occupation",
            "Hours per week",
            "Capital gain",
            "Capital loss"
        ],
        "Selected value": [
            age,
            sex,
            race,
            marital_status,
            relationship,
            native_country,
            education_label,
            workclass,
            occupation,
            hours_per_week,
            capital_gain,
            capital_loss
        ]
    }
)

st.markdown("## Input preview")
st.caption("Review the selected values before running prediction.")
st.dataframe(preview_df, use_container_width=True, hide_index=True)

predict_button = st.button("Predict income level")


# ---------------------------------------------------------
# Prediction result
# ---------------------------------------------------------

if predict_button:
    model_input = preprocess_user_input(user_input)

    prediction = model.predict(model_input)[0]
    prediction_label = inverse_target_mapping.get(int(prediction), str(prediction))

    probability_low = None
    probability_high = None

    if hasattr(model, "predict_proba"):
        prediction_proba = model.predict_proba(model_input)[0]
        probability_low = prediction_proba[0]
        probability_high = prediction_proba[1]

    st.markdown("## Prediction result")

    if prediction_label == ">50K":
        prediction_class = "prediction-high"
        prediction_color = "#0ea66b"
        group_text = "Higher income group"
    else:
        prediction_class = "prediction-low"
        prediction_color = "#0b5cad"
        group_text = "Lower income group"

    probability_text = ""
    if probability_high is not None:
        probability_text = f"Estimated probability of >50K: {probability_high * 100:.2f}%"

    st.markdown(
        f"""
        <div class="{prediction_class}">
            <div class="prediction-title">Predicted income level</div>
            <div class="prediction-value" style="color:{prediction_color};">{prediction_label}</div>
            <div style="font-size:1rem;color:#314b5f;">{group_text}</div>
            <div style="margin-top:0.5rem;color:#66788a;font-size:0.9rem;">{probability_text}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if probability_low is not None and probability_high is not None:
        st.progress(float(probability_high))

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Probability of <=50K", f"{probability_low * 100:.2f}%")

        with col2:
            st.metric("Probability of >50K", f"{probability_high * 100:.2f}%")

    st.markdown("## Prediction insights")

    insights = generate_insights(
        user_input,
        prediction_label,
        probability_high if probability_high is not None else 0.5
    )

    for insight in insights:
        st.info(insight)

    st.warning(
        "These insights describe model behavior and historical dataset patterns. "
        "They should not be treated as real-world income judgments or personal recommendations."
    )


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.markdown(
    """
    <div class="footer-note">
        <b>Model:</b> XGBoost Classifier<br>
        <b>Prediction task:</b> Classify income level as &lt;=50K or &gt;50K.<br>
        <b>Dataset:</b> 
        <a href="https://www.kaggle.com/datasets/lodetomasi1995/income-classification" target="_blank">
        Income Classification dataset on Kaggle
        </a>
    </div>
    """,
    unsafe_allow_html=True
)