import numpy as np
import pandas as pd
from joblib import load

# Load the trained model and columns
model_lr = load("laptop_price_predictor_lr.pkl")
model_rf = load("laptop_price_predictor_rf.pkl")

model_columns = load("model-columns.pkl")

# Initialize input dataframe with 0s
data = pd.DataFrame(0, index=[0], columns=model_columns)

# Convert numeric columns to float
numeric_cols = ['Inches','Weight','ppi','SSD','HDD','Ram','X_res','Y_res']
data[numeric_cols] = data[numeric_cols].astype(float)

# Continuous inputs
data.at[0, 'Inches'] = float(input("Enter screen size (in inches, e.g., 15.6): "))
data.at[0, 'Ram'] = float(input("Enter RAM size (GB): "))
data.at[0, 'Weight'] = float(input("Enter weight (kg, e.g., 2.5): "))
data.at[0, 'SSD'] = float(input("Enter SSD size (GB): "))
data.at[0, 'HDD'] = float(input("Enter HDD size (GB, 0 if none): "))
data.at[0, 'Touchscreen'] = int(input("Touchscreen? 1 for Yes, 0 for No: "))
data.at[0, 'Ips'] = int(input("IPS Panel? 1 for Yes, 0 for No: "))
data.at[0, 'X_res'] = float(input("Enter X resolution (pixels, e.g., 1920): "))
data.at[0, 'Y_res'] = float(input("Enter Y resolution (pixels, e.g., 1080): "))
data.at[0, 'ppi'] = np.sqrt(data.at[0,'X_res']**2 + data.at[0,'Y_res']**2)/data.at[0,'Inches']

# Categorical inputs
def choose_option(prefix):
    options = [col.replace(prefix+"_", "") for col in model_columns if col.startswith(prefix+"_")]
    print(f"\nAvailable {prefix}:")
    for i, opt in enumerate(options):
        print(f"{i+1}. {opt}")
    choice = int(input(f"Select {prefix} number: "))
    selected = options[choice-1]
    data.at[0, f"{prefix}_{selected}"] = 1

choose_option("Company")
choose_option("TypeName")
choose_option("OpSys")
choose_option("Cpu_Brand")
choose_option("Gpu_Brand")

# Prediction
prediction_linear = model_lr.predict(data)[0]
prediction_real = max(np.exp(prediction_linear), 100)

prediction_rf = model_rf.predict(data)[0]

# Hybrid selection
if prediction_real < 2300:
    final_price = prediction_real
    model_used = "Linear Regression"
else:
    final_price = prediction_rf
    model_used = "Random Forest"

print(pd.DataFrame(data, columns=model_columns))

print(f"\nFinal Predicted Laptop Price: €{final_price:.2f} ({model_used})")
