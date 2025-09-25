import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox

# =========================
# STEP 0: Setup Output Folder
# =========================
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# STEP 1: Load Dataset
# =========================
data = pd.read_csv("bengaluru_house_prices.csv")

# Clean and preprocess
data = data.dropna(subset=['size', 'total_sqft', 'location', 'price'])

# Extract number of rooms (BHK) from "size"
data['rooms'] = data['size'].str.extract(r'(\d+)').astype(float)

# Handle ranges in "total_sqft" like "1365-1700"
def handle_sqft(x):
    try:
        if '-' in str(x):
            low, high = x.split('-')
            return (float(low) + float(high)) / 2
        else:
            return float(x)
    except:
        return None

data['area'] = data['total_sqft'].apply(handle_sqft)
data = data.dropna(subset=['area', 'rooms'])

# Encode categorical "location"
le = LabelEncoder()
data['location'] = le.fit_transform(data['location'])

# Features and target
X = data[['area', 'rooms', 'location']]
y = data['price']

# =========================
# STEP 2: Train Model
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# STEP 3: Evaluate Model
# =========================
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Save evaluation results
results_text = []
results_text.append("===== Model Evaluation =====")
results_text.append(f"Mean Absolute Error (MAE): {mae}")
results_text.append(f"Mean Squared Error (MSE): {mse}")
results_text.append(f"R² Score: {r2}")

results_text.append("\n===== Coefficients Interpretation =====")
results_text.append(f"Intercept: {model.intercept_}")
results_text.append(f"Coefficients (area, rooms, location): {model.coef_}")
results_text.append("Interpretation:")
results_text.append(f"- For each additional sqft of area, price changes by ~{model.coef_[0]:.2f} units.")
results_text.append(f"- For each additional room (BHK), price changes by ~{model.coef_[1]:.2f} units.")
results_text.append(f"- Location coefficient encodes impact of neighborhoods on price.")

with open(os.path.join(OUTPUT_DIR, "evaluation.txt"), "w") as f:
    f.write("\n".join(results_text))

print("\n".join(results_text))
print(f"\nEvaluation results saved to {os.path.join(OUTPUT_DIR, 'evaluation.txt')}")

# =========================
# STEP 4: Plot Regression Line (area vs price)
# =========================
plt.figure(figsize=(8,6))
plt.scatter(X_test['area'], y_test, color="blue", label="Actual Prices", alpha=0.5)
plt.scatter(X_test['area'], y_pred, color="red", label="Predicted Prices", alpha=0.5)
plt.xlabel("Area (sqft)")
plt.ylabel("Price (Lakhs)")
plt.title("Area vs Price (Linear Regression)")
plt.legend()

plot_path = os.path.join(OUTPUT_DIR, "regression_plot.png")
plt.savefig(plot_path)
plt.show()

print(f"Regression plot saved to {plot_path}")

# =========================
# STEP 5: GUI for Prediction
# =========================
def predict_price():
    try:
        area = float(entry_area.get())
        rooms = float(entry_rooms.get())
        location = entry_location.get()

        # Check if location exists in dataset
        if location not in le.classes_:
            messagebox.showerror("Error", f"Location '{location}' not found in dataset!")
            return

        loc_encoded = le.transform([location])[0]
        prediction = model.predict([[area, rooms, loc_encoded]])[0]

        messagebox.showinfo("Prediction", f"Predicted House Price: ₹ {prediction:.2f} Lakhs")

    except Exception as e:
        messagebox.showerror("Error", str(e))

root = tk.Tk()
root.title("Indian House Price Predictor")

tk.Label(root, text="Area (sqft):").grid(row=0, column=0, padx=10, pady=5)
entry_area = tk.Entry(root)
entry_area.grid(row=0, column=1, padx=10, pady=5)

tk.Label(root, text="Number of Rooms (BHK):").grid(row=1, column=0, padx=10, pady=5)
entry_rooms = tk.Entry(root)
entry_rooms.grid(row=1, column=1, padx=10, pady=5)

tk.Label(root, text="Location:").grid(row=2, column=0, padx=10, pady=5)
entry_location = tk.Entry(root)
entry_location.grid(row=2, column=1, padx=10, pady=5)

tk.Button(root, text="Predict Price", command=predict_price).grid(row=3, column=0, columnspan=2, pady=10)

root.mainloop()
