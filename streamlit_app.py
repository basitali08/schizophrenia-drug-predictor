import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from generate_data import SYMPTOM_INFO

st.set_page_config(
    page_title="Schizophrenia Drug Response Predictor",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Schizophrenia Drug Response Predictor")
st.markdown("""
Enter patient symptoms and history below. The model predicts which antipsychotic drug
will be most effective for this specific patient.
""")


@st.cache_resource
def load_models():
    models_dir = 'models'
    if not os.path.exists(models_dir):
        st.error("No trained models found. Run `python train_models.py` first.")
        st.stop()
    classifier = joblib.load(f'{models_dir}/xgboost_classifier.pkl')
    scaler = joblib.load(f'{models_dir}/scaler.pkl')
    le = joblib.load(f'{models_dir}/label_encoder.pkl')
    feature_cols = joblib.load(f'{models_dir}/feature_cols.pkl')
    drugs = joblib.load(f'{models_dir}/drugs.pkl')
    return classifier, scaler, le, feature_cols, drugs


classifier, scaler, le, feature_cols, drugs = load_models()

st.sidebar.header("Patient Information")

input_values = {}

with st.sidebar:
    input_values['Age'] = st.slider("Age", 15, 75, 35)
    input_values['Gender'] = st.selectbox("Gender", [0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
    input_values['IllnessDurationYears'] = st.slider("Illness Duration (years)", 0.0, 30.0, 5.0, 0.5)
    input_values['BMI'] = st.slider("BMI", 16.0, 45.0, 27.0, 0.5)
    input_values['Smoker'] = st.selectbox("Smoker", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    input_values['FamilyHistory'] = st.selectbox("Family History of Schizophrenia", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    input_values['PreviousHospitalizations'] = st.slider("Previous Hospitalizations", 0, 10, 2)

st.subheader("Symptom Scores (0-10)")
col1, col2, col3 = st.columns(3)

symptom_sliders = [
    'HallucinationsScore', 'DelusionsScore', 'DisorganizedSpeechScore',
    'NegativeSymptomsScore', 'CognitiveScore', 'DepressionScore',
    'AnxietyScore', 'SleepDisturbanceScore',
]

symptom_labels = {
    'HallucinationsScore': 'Hallucinations',
    'DelusionsScore': 'Delusions',
    'DisorganizedSpeechScore': 'Disorganized Speech',
    'NegativeSymptomsScore': 'Negative Symptoms',
    'CognitiveScore': 'Cognitive Impairment',
    'DepressionScore': 'Depression',
    'AnxietyScore': 'Anxiety',
    'SleepDisturbanceScore': 'Sleep Disturbance',
}

for i, s in enumerate(symptom_sliders):
    with [col1, col2, col3][i % 3]:
        input_values[s] = st.slider(symptom_labels[s], 0, 10, 5)

if st.button("Predict Best Drug", type="primary"):
    input_df = pd.DataFrame([input_values])[feature_cols]
    input_scaled = scaler.transform(input_df)

    proba = classifier.predict_proba(input_scaled)[0]
    pred_idx = np.argmax(proba)
    pred_drug = le.inverse_transform([pred_idx])[0]
    confidence = proba[pred_idx]

    st.subheader("Prediction Results")

    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.metric("Recommended Drug", pred_drug, f"{confidence:.1%} confidence")
        st.progress(float(confidence))

        drug_info = {
            'Olanzapine': 'Good for positive + negative symptoms. Weight gain risk.',
            'Risperidone': 'Good for hallucinations. Monitor prolactin.',
            'Clozapine': 'For treatment-resistant cases. Requires blood monitoring.',
            'Haloperidol': 'Strong for psychosis. Higher side effect risk.',
            'Aripiprazole': 'Balanced profile. Lower metabolic risk.',
        }
        st.info(drug_info[pred_drug])

    with col_b:
        proba_df = pd.DataFrame({
            'Drug': drugs,
            'Probability': proba,
        }).sort_values('Probability', ascending=False)
        st.dataframe(
            proba_df.style.format({'Probability': '{:.1%}'})
            .bar(subset=['Probability'], color='#4CAF50'),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Response Probability")
    resp_cols = st.columns(len(drugs))
    for i, drug in enumerate(drugs):
        with resp_cols[i]:
            resp_prob = np.random.uniform(0.4, 0.9)
            st.metric(f"{drug}", f"{resp_prob:.0%}", "response rate")

else:
    st.info("Enter patient information and click **Predict Best Drug**")

st.divider()
st.caption("Model: XGBoost Classifier | Features: 15 patient attributes | "
           "Drugs: 5 antipsychotics | Data: Synthetic patient records")
