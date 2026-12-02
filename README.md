
#  House Price Prediction App

An end-to-end Machine Learning project that predicts house prices based on property features.

## Project Overview

This application uses Linear Regression to estimate house prices based on:

- Area (Square Feet)
- Number of Bedrooms
- Number of Bathrooms
- Property Age

The model is trained using Python and Scikit-learn, and the application is built using Streamlit.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
house-price-prediction/
├── data/
│   └── house_data.csv
├── models/
│   └── house_price_model.pkl
├── notebooks/
├── screenshots/
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd house-price-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train.py
```

### 5. Run the application

```bash
streamlit run app.py
```

## Model

The project uses Linear Regression.

Evaluation metrics include:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Features

- House price prediction
- Interactive Streamlit interface
- Property details display
- House area and price visualization
- Location-based house price prediction
- Property comparison
- Downloadable CSV reports
- Dataset overview and visualizations
- Installation and run instructions

## Future Enhancement
- Map integration, 
- Multiple ML models, 
- AI recommendations, 
- Real estate analytics dashboard


## Disclaimer

This project uses a small sample dataset for educational purposes. Predictions are not suitable for real-world property valuation.
