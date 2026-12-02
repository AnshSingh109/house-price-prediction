
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="House Price Prediction App",
    page_icon="🏠",
    layout="wide"
)

# --------------------------------------------------
# Load Model and Dataset
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/house_price_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("data/house_data.csv")

model = load_model()
data = load_data()

locations = sorted(data["Location"].unique().tolist())

# --------------------------------------------------
# Session State
# Store results so they remain available after reruns
# --------------------------------------------------

if "prediction_report" not in st.session_state:
    st.session_state.prediction_report = None

if "comparison_report" not in st.session_state:
    st.session_state.comparison_report = None

# --------------------------------------------------
# Prediction Function
# --------------------------------------------------

def predict_price(area, bedrooms, bathrooms, age, location):

    input_data = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Age": [age],
        "Location": [location]
    })

    input_data = pd.get_dummies(
        input_data,
        columns=["Location"],
        dtype=int
    )

    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    predicted_price = model.predict(input_data)[0]

    return predicted_price

# --------------------------------------------------
# App Title
# --------------------------------------------------

st.title("🏠 House Price Prediction App")

st.write(
    "Predict house prices, compare properties, "
    "and download property reports."
)

st.divider()

# --------------------------------------------------
# Feature 1: Single House Prediction
# --------------------------------------------------

st.header("1. House Price Prediction")

col1, col2 = st.columns(2)

with col1:

    area = st.number_input(
        "Area (sq ft)",
        min_value=100,
        max_value=10000,
        value=1500,
        step=100,
        key="single_area"
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        key="single_bedrooms"
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=2,
        key="single_bathrooms"
    )

with col2:

    age = st.number_input(
        "Property Age (years)",
        min_value=0,
        max_value=100,
        value=5,
        key="single_age"
    )

    location = st.selectbox(
        "Location",
        locations,
        key="single_location"
    )

if st.button("Predict House Price", type="primary"):

    predicted_price = predict_price(
        area,
        bedrooms,
        bathrooms,
        age,
        location
    )

    # Save prediction for report
    st.session_state.prediction_report = {
        "Report Type": "Single Property",
        "Area (sq ft)": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Age (years)": age,
        "Location": location,
        "Predicted Price (Lakhs)": round(
            float(predicted_price), 2
        )
    }

    st.success("Prediction Completed!")

    st.metric(
        "Predicted House Price",
        f"₹ {predicted_price:.2f} Lakhs"
    )

st.divider()

# --------------------------------------------------
# Feature 2: Property Comparison
# --------------------------------------------------

st.header("2. Property Comparison")

property_a, property_b = st.columns(2)

with property_a:

    st.subheader("🏡 Property A")

    area_a = st.number_input(
        "Area (sq ft)",
        min_value=100,
        max_value=10000,
        value=1500,
        step=100,
        key="area_a"
    )

    bedrooms_a = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        key="bedrooms_a"
    )

    bathrooms_a = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=2,
        key="bathrooms_a"
    )

    age_a = st.number_input(
        "Property Age (years)",
        min_value=0,
        max_value=100,
        value=5,
        key="age_a"
    )

    location_a = st.selectbox(
        "Location",
        locations,
        key="location_a"
    )

with property_b:

    st.subheader("🏡 Property B")

    area_b = st.number_input(
        "Area (sq ft)",
        min_value=100,
        max_value=10000,
        value=2000,
        step=100,
        key="area_b"
    )

    bedrooms_b = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=4,
        key="bedrooms_b"
    )

    bathrooms_b = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=3,
        key="bathrooms_b"
    )

    age_b = st.number_input(
        "Property Age (years)",
        min_value=0,
        max_value=100,
        value=3,
        key="age_b"
    )

    location_b = st.selectbox(
        "Location",
        locations,
        key="location_b"
    )

if st.button("Compare Properties", type="primary"):

    price_a = predict_price(
        area_a,
        bedrooms_a,
        bathrooms_a,
        age_a,
        location_a
    )

    price_b = predict_price(
        area_b,
        bedrooms_b,
        bathrooms_b,
        age_b,
        location_b
    )

    difference = abs(price_a - price_b)

    # Save comparison for report
    st.session_state.comparison_report = {
        "Report Type": "Property Comparison",
        "Property A Area": area_a,
        "Property A Bedrooms": bedrooms_a,
        "Property A Bathrooms": bathrooms_a,
        "Property A Age": age_a,
        "Property A Location": location_a,
        "Property A Price (Lakhs)": round(
            float(price_a), 2
        ),
        "Property B Area": area_b,
        "Property B Bedrooms": bedrooms_b,
        "Property B Bathrooms": bathrooms_b,
        "Property B Age": age_b,
        "Property B Location": location_b,
        "Property B Price (Lakhs)": round(
            float(price_b), 2
        ),
        "Price Difference (Lakhs)": round(
            float(difference), 2
        )
    }

    st.subheader("Comparison Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Property A Price",
            f"₹ {price_a:.2f} Lakhs"
        )

    with result_col2:
        st.metric(
            "Property B Price",
            f"₹ {price_b:.2f} Lakhs"
        )

    st.info(
        f"Price Difference: ₹ {difference:.2f} Lakhs"
    )

    if price_a < price_b:
        st.write("Property A has the lower predicted price.")
    elif price_b < price_a:
        st.write("Property B has the lower predicted price.")
    else:
        st.write("Both properties have the same predicted price.")

    comparison_data = pd.DataFrame({
        "Property": ["Property A", "Property B"],
        "Predicted Price": [price_a, price_b]
    })

    st.bar_chart(
        comparison_data.set_index("Property")
    )

st.divider()

# --------------------------------------------------
# Feature 3: Downloadable Property Report
# --------------------------------------------------

st.header("3. Download Property Report")

st.write(
    "Download your latest prediction or property "
    "comparison as a CSV report."
)

report_options = []

if st.session_state.prediction_report is not None:
    report_options.append("Latest Single Property Prediction")

if st.session_state.comparison_report is not None:
    report_options.append("Latest Property Comparison")

if report_options:

    selected_report = st.selectbox(
        "Choose Report",
        report_options
    )

    if selected_report == "Latest Single Property Prediction":

        report_data = pd.DataFrame([
            st.session_state.prediction_report
        ])

    else:

        report_data = pd.DataFrame([
            st.session_state.comparison_report
        ])

    # Convert report into downloadable CSV
    csv_data = report_data.to_csv(
        index=False
    ).encode("utf-8")

    st.dataframe(
        report_data,
        use_container_width=True
    )

    st.download_button(
        label="Download Report as CSV",
        data=csv_data,
        file_name="house_property_report.csv",
        mime="text/csv"
    )

else:

    st.info(
        "First make a prediction or compare two properties. "
        "Then your report will be available here."
    )

st.divider()

# --------------------------------------------------
# Dataset Overview
# --------------------------------------------------

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Properties", len(data))

with col2:
    st.metric(
        "Average Price",
        f"₹ {data['Price'].mean():.2f} Lakhs"
    )

with col3:
    st.metric(
        "Available Locations",
        data["Location"].nunique()
    )

# --------------------------------------------------
# Area vs Price Graph
# --------------------------------------------------

st.subheader("Area vs House Price")

fig, ax = plt.subplots()

ax.scatter(
    data["Area"],
    data["Price"]
)

ax.set_xlabel("Area (sq ft)")
ax.set_ylabel("Price (Lakhs)")
ax.set_title("House Area and Price Relationship")

st.pyplot(fig)

# --------------------------------------------------
# Average Price by Location
# --------------------------------------------------

st.subheader("Average Price by Location")

location_prices = data.groupby("Location")["Price"].mean()

st.bar_chart(location_prices)

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "House Price Prediction App | "
    "Python, Pandas, Scikit-learn and Streamlit"
)

st.caption(
    "This project uses a small synthetic learning dataset. "
    "Predictions are not real market valuations."
)
