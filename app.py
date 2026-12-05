import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Risk", )

@st.cache_resource
def load_model():
    return joblib.load("heart_model.joblib")

model = load_model()

st.title("Heart Disease Risk Predictor")
st.caption("Learning project, not medical advice.")

threshold = st.sidebar.slider("Decision threshold", 0.1, 0.9, 0.3, 0.05)
st.sidebar.write("Lower threshold = catches more sick patients, but more false alarms.")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 90, 55)
    sex = st.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest pain type (code)", [0, 1, 2, 3])
    trestbps = st.slider("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = st.slider("Cholesterol (mg/dl)", 100, 600, 240)
    fbs = st.selectbox("Fasting blood sugar > 120?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    restecg = st.selectbox("Resting ECG (code)", [0, 1, 2])

with col2:
    thalach = st.slider("Maximum heart rate", 60, 210, 150)
    exang = st.selectbox("Exercise-induced chest pain?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    oldpeak = st.slider("ST depression (oldpeak)", 0.0, 7.0, 1.0, 0.1)
    slope = st.selectbox("Slope of peak exercise ST (code)", [0, 1, 2])
    ca = st.selectbox("Major vessels blocked (0-4)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thal test (code)", [0, 1, 2, 3])

if st.button("Predict"):
    patient = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }])
    risk = model.predict_proba(patient)[0, 1]

    st.metric("Estimated risk", f"{risk:.1%}")
    st.progress(float(risk))
    if risk >= threshold:
        st.error("HIGH RISK: consult a doctor.")
    else:
        st.success("Low risk")