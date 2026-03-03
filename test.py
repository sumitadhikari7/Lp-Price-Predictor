import numpy as np
import pandas as pd
from joblib import load

# Load the trained model and columns
model = load("laptop_price_predictor_lr.pkl")
model_columns = load("model-columns.pkl")

# Initialize DataFrame with zeros and correct numeric types
data = pd.DataFrame(0, index=[0], columns=model_columns)
numeric_cols = ['Inches', 'Weight', 'ppi', 'SSD', 'HDD', 'Ram', 'Touchscreen', 'Ips', 'X_res', 'Y_res']
data[numeric_cols] = data[numeric_cols].astype(float)

# --- Dummy / Test Data (worst specs) ---
data.at[0, 'Inches'] = 10.2
data.at[0, 'Ram'] = 2
data.at[0, 'Weight'] = 1.2
data.at[0, 'SSD'] = 32
data.at[0, 'HDD'] = 0
data.at[0, 'Touchscreen'] = 0
data.at[0, 'Ips'] = 0
data.at[0, 'X_res'] = 1366
data.at[0, 'Y_res'] = 768
data.at[0, 'ppi'] = np.sqrt(data.at[0,'X_res']**2 + data.at[0,'Y_res']**2)/data.at[0,'Inches']

# --- Set categorical dummy values ---
def set_dummy(prefix, value):
    col_name = f"{prefix}_{value}"
    if col_name in model_columns:
        data.at[0, col_name] = 1

set_dummy("Company", "Others")        # lowest frequency / cheap brand
set_dummy("TypeName", "Netbook")      # small, cheap form factor
set_dummy("OpSys", "Linux")           # cheap / free OS
set_dummy("Cpu_Brand", "intel core i3") # low-end CPU
set_dummy("Gpu_Brand", "Intel")       # integrated GPU

# --- Prediction ---
prediction = model.predict(data)[0]
prediction_real = max(np.exp(prediction), 100)
print(f"Predicted Laptop Price for dummy specs: €{prediction_real:.2f}")


df = pd.read_csv("/home/sumit/Documents/Github/Lp-Price-Predictor/Laptop-Price-Preprocessed.csv")
print(df['Price_euros'].describe())