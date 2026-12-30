
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load("models/sediment_model.pkl")

print("\nSMART DRAINAGE SEDIMENT PREDICTION")
print("----------------------------------")

# Get user input
current_sediment = float(
    input("Enter current sediment percentage: ")
)

rainfall = float(
    input("Enter previous 7-day rainfall in mm: ")
)

# Validate input
if not 0 <= current_sediment <= 100:
    raise ValueError("Sediment percentage must be between 0 and 100.")

if rainfall < 0:
    raise ValueError("Rainfall cannot be negative.")

# Prepare input
input_data = pd.DataFrame(
    [[current_sediment, rainfall]],
    columns=[
        "current_sediment_pct",
        "rainfall_7day_mm"
    ]
)

# Predict
prediction = model.predict(input_data)[0]

prediction = np.clip(prediction, 0, 100)

print("\nPREDICTION RESULT")
print("-----------------")
print("Current Sediment:", current_sediment, "%")
print("Previous 7-Day Rainfall:", rainfall, "mm")
print("Predicted Sediment After 7 Days:",
      round(float(prediction), 2), "%")
