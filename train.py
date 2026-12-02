
import pandas as pd

# Load dataset
data = pd.read_csv("data/house_data.csv")

print(data.head())
print(data.shape)
print(data["Location"].unique())

# Display first five rows
print(data.head())

# Dataset information
print(data.info())

# Statistical summary
print(data.describe())

# Check missing values
print(data.isnull().sum())


# Now we'll understand how house area relates to house price using a scatter plot.

import matplotlib.pyplot as plt

# Relationship between Area and Price
plt.scatter(data["Area"], data["Price"])

plt.xlabel("Area (Square Feet)")
plt.ylabel("Price (Lakhs)")
plt.title("House Area vs Price")

plt.show(block=False)
plt.pause(2)
plt.close()


# Separate input features and target
X = data[["Area", "Bedrooms", "Bathrooms", "Age", "Location"]]
y = data["Price"]

# Convert Location into numerical columns
X = pd.get_dummies(X, columns=["Location"], dtype=int)

print("Features after encoding:")
print(X.head())


print("\nTarget:")
print(y.head())



from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))



from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("Model training completed!")



# Make predictions on test data
predictions = model.predict(X_test)

print("Predicted Prices:")
print(predictions)

print("\nActual Prices:")
print(y_test.values)


# Compare actual and predicted prices
comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

print("\nPrediction Comparison:")
print(comparison)


from sklearn.metrics import mean_absolute_error

# Calculate MAE
mae = mean_absolute_error(y_test, predictions)

print("\nMean Absolute Error:", mae)
print(f"Average prediction error: ₹{mae:.2f} lakh")



from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Calculate MSE
mse = mean_squared_error(y_test, predictions)

# Calculate RMSE
rmse = np.sqrt(mse)

# Calculate R2 Score
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)



import joblib

# Save the trained model
joblib.dump(model, "models/house_price_model.pkl")

print("Model saved successfully!")
