import numpy as np
import pandas as pd
from joblib import load

# Load the trained model and columns
model_lr = load("laptop_price_predictor_lr.pkl")
model_rf = load("laptop_price_predictor_rf.pkl")

model_columns = load("model-columns.pkl")

# Initialize DataFrame with zeros and correct numeric types
data = pd.DataFrame(0, index=[0], columns=model_columns)
numeric_cols = ['Inches', 'Weight', 'ppi', 'SSD', 'HDD', 'Ram', 'Touchscreen', 'Ips', 'X_res', 'Y_res']
data[numeric_cols] = data[numeric_cols].astype(float)

# --- Dummy / Test Data (worst specs) ---
data.at[0, 'Inches'] = 15.6
data.at[0, 'Ram'] = 8
data.at[0, 'Weight'] = 2.2
data.at[0, 'SSD'] = 256
data.at[0, 'HDD'] = 0
data.at[0, 'Touchscreen'] = 1
data.at[0, 'Ips'] = 1
data.at[0, 'X_res'] = 1920
data.at[0, 'Y_res'] = 1080
data.at[0, 'ppi'] = np.sqrt(data.at[0,'X_res']**2 + data.at[0,'Y_res']**2)/data.at[0,'Inches']
# --- Set categorical dummy values ---
def set_dummy(prefix, value):
    col_name = f"{prefix}_{value}"
    if col_name in model_columns:
        data.at[0, col_name] = 1

set_dummy("Company", "Acer")
set_dummy("TypeName", "Gaming")
set_dummy("OpSys", "Windows 10")
set_dummy("Cpu_Brand", "intel core i5")
set_dummy("Gpu_Brand", "Intel")

# --- Prediction ---
prediction = model_lr.predict(data)[0]
prediction_real = max(np.exp(prediction), 100)
print(f"Predicted Laptop Price for dummy specs: €{prediction_real:.2f}")

prediction_rf = model_rf.predict(data)[0]
print(f"\nPrediction using Random Forest: {prediction_rf}")

df = pd.read_csv("/home/sumit/Documents/Github/Lp-Price-Predictor/Laptop-Price-Preprocessed.csv")
print(df['Price_euros'].describe())