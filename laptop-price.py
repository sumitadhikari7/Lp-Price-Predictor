import numpy as np
import pandas as pd

from joblib import load

# Load the trained model
model = load("laptop_price_predictor_rf.pkl")
model_columns = load("model-columns.pkl")
data = pd.DataFrame(0, index=[0], columns=model_columns) 
"""
0 → every cell in the DataFrame is initialized with the value 0.
index=[0] → the DataFrame has one row, with index 0.
"""

data[['Inches','Weight', 'ppi']] = data[['Inches','Weight', 'ppi']].astype(float)

data.loc[0] = 0


data.at[0, 'Inches'] = float(input("Enter screen size (in inches, e.g., 15.6): "))
data.at[0, 'Ram'] = int(input("Enter RAM size (GB): "))
data.at[0, 'Weight'] = float(input("Enter weight (kg, e.g., 2.5): "))
data.at[0, 'SSD'] = int(input("Enter SSD size (GB): "))
data.at[0, 'HDD'] = int(input("Enter HDD size (GB, 0 if none): "))
data.at[0, 'Touchscreen'] = int(input("Touchscreen? 1 for Yes, 0 for No: "))
data.at[0, 'Ips'] = int(input("IPS Panel? 1 for Yes, 0 for opNo: "))
data.at[0, 'X_res'] = int(input("Enter X resolution (pixels, e.g., 1920): "))
data.at[0, 'Y_res'] = int(input("Enter Y resolution (pixels, e.g., 1080): "))
data.at[0, 'ppi'] = np.sqrt(data.at[0,'X_res']**2 + data.at[0,'Y_res']**2)/data.at[0,'Inches']


# Categorical Inputs

def choose_option(prefix):
    options = [col.replace(prefix+"_", "") for col in model_columns if col.startswith(prefix+"_")]
    print(f"Available {prefix}: \n")
    for i, opt in enumerate(options):
        print(f"{i+1}. {opt}")
    
    choice = int(input(f"Select {prefix} number: "))
    selected = options[choice-1]
    data.at[0,f"{prefix}_{selected}"] = 1

choose_option("Company")
choose_option("TypeName")
choose_option("OpSys")
choose_option("Cpu_Brand")
choose_option("Gpu_Brand")

prediction_log = model.predict(data)[0]
prediction_real = np.exp(prediction_log)
print(f"\nPredicted Laptop Price: €{prediction_real:.2f}")