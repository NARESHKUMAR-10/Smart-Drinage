
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("dataset/sediment_data.csv")

# Input features
X = data[
    ["current_sediment_pct", "rainfall_7day_mm"]
]

# Output target
y = data["sediment_after_7days_pct"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

# Calculate performance
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMACHINE LEARNING MODEL RESULTS")
print("--------------------------------")
print("Algorithm: Linear Regression")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Save trained model
joblib.dump(model, "models/sediment_model.pkl")

print("\nModel successfully trained!")
print("Model saved inside models folder.")
