
import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Load model and dataset
model = joblib.load("models/house_price_model.pkl")
data = pd.read_csv("data/house_data.csv")

# App heading
st.title("🏠 House Price Prediction App")
st.write("Predict the estimated price of a house using Machine Learning.")

st.divider()

# Input section
st.subheader("Enter Property Details")

area = st.number_input(
    "Area (Square Feet)",
    min_value=100,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

age = st.number_input(
    "Property Age (Years)",
    min_value=0,
    max_value=100,
    value=5
)

# Prediction
if st.button("Predict House Price", type="primary"):

    input_data = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Age": [age]
    })

    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("Prediction Result")

    st.metric(
        label="Estimated House Price",
        value=f"₹{prediction:.2f} Lakh"
    )

    # Display property details
    st.subheader("Your Property Details")

    col1, col2 = st.columns(2)

    col1.metric("Area", f"{area} sq. ft.")
    col1.metric("Bedrooms", bedrooms)

    col2.metric("Bathrooms", bathrooms)
    col2.metric("Property Age", f"{age} years")

# Dataset visualization
st.divider()

st.subheader("House Area vs Price")

st.write(
    "Explore how house area is related to price in our sample dataset."
)

chart_data = data[["Area", "Price"]].set_index("Area")

st.line_chart(chart_data)

st.caption(
    "Note: This chart uses our small practice dataset."
)
