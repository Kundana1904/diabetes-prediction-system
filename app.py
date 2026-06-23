import streamlit as st
import numpy as np
import joblib
import pandas as pd
model=joblib.load("model.pkl")
scaler=joblib.load("scaler.pkl")
st.title("Diabetes Prediction System")
pregnancies=st.number_input("Pregnancies",0,20)
glucose=st.number_input("Glucose",0,300)
bp=st.number_input("Blood Pressure",0,200)
skin=st.number_input("Skin Thickness",0,100)
insulin=st.number_input("Insulin",0,1000)
bmi=st.number_input("BMI",0.0,70.0)
dpf=st.number_input("Diabetes Pedigree Function",0.0,5.0)
age=st.number_input("Age",1,100)
if st.button("Predict"):
    data=np.array([[pregnancies,
                    glucose,
                    bp,
                    skin,
                    insulin,
                    bmi,
                    dpf,
                    age]])
    data=scaler.transform(data)
    prediction=model.predict(data)
    probability=model.predict_proba(data)
    if prediction[0]==1:
        st.error("High Risk of Diabetes")
    else:
        st.success("Low Risk of Diabetes")
    st.write(
        f"Probability:{probability[0][1]*100:.2f}%"
    )
    st.sidebar.header("About")
    st.sidebar.write(
        "This application predicts the likelihood of diabetes using a Machine Learning model."
    )
    st.subheader("Importance Features")
    st.image("feature_importance.png")
    history=pd.DataFrame({
        "Glucose":[glucose],
        "BMI":[bmi],
        "Age":[age],
        "Prediction":[prediction[0]]
    })
    history.to_csv(
        "prediction_history.csv",
        model="a",
        header=False,
        index=False
    )
    risk=probability[0][1]*100
    if risk<30:
        st.success("Low Risk")
    elif risk<70:
        st.warning("Moderate Risk")
    else:
        st.error("High Risk")
st.subheader("Model Performance")
st.write("Accuracy:78.34%")
st.write("Algorith:Random Forest")
st.write("Dataset:Pima Indians Diabetes Dataset")
    