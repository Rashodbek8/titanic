"""Streamlit web app: enter passenger details -> survival probability.

Run locally:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

from preprocess import preprocess

saved = joblib.load("model.pkl")
model, fill_values = saved["model"], saved["fill_values"]

st.title("🚢 Titanic Survival Predictor")
st.caption(f"Model: {saved['name']}")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    gender = st.radio("Gender", ["male", "female"])
    age = st.slider("Age", 0, 80, 30)
    embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"],
                            format_func=lambda p: {"S": "Southampton", "C": "Cherbourg",
                                                   "Q": "Queenstown"}[p])
with col2:
    sibsp = st.number_input("Siblings / spouses aboard", 0, 8, 0)
    parch = st.number_input("Parents / children aboard", 0, 6, 0)
    fare = st.number_input("Fare (£)", 0.0, 520.0, 15.0)

if st.button("Predict"):
    passenger = pd.DataFrame([{"Pclass": pclass, "Gender": gender, "Age": age, "SibSp": sibsp,
                               "Parch": parch, "Fare": fare, "Embarked": embarked}])
    X = preprocess(passenger, fill_values)
    prob = model.predict_proba(X)[0][1]          # probability of class 1 = survived
    if prob >= 0.5:
        st.success(f"Survived ✅  (probability {prob:.0%})")
    else:
        st.error(f"Did not survive ❌  (survival probability {prob:.0%})")
    st.progress(float(prob))

with st.expander("Model evaluation"):
    st.dataframe(saved["results"])
