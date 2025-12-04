
import streamlit as st
import pickle
import json
import numpy as np

# Load model
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load feature list
with open("feature_columns.json", "r") as f:
    feature_cols = json.load(f)

st.title("🏡 California House Price Prediction App")

st.write("Enter details below:")

inputs = {}
for col in feature_cols:
    inputs[col] = st.number_input(col, value=0.0)

if st.button("Predict Price"):
    data = np.array([list(inputs.values())])
    pred = model.predict(data)[0]
    st.success(f"🏠 Predicted House Price: ${pred:,.2f}")
