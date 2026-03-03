import numpy as np
import pandas as pd

from joblib import load

# Load the trained model
model = load("laptop_price_predictor_rf.pkl")
model_columns = load("model-columns.pkl")

def get_user_input():

    data={}

    print("\nEnter Laptop Specs: \n")

    data["Inches"] = float(input("Screen Size (Inches): "))
    data["Ram"] = int(input("RAM (GB): "))
    data["Weight"] = float(input("Weight (kg): "))

    for col in model_columns:
        if col not in data:
            data[col] = 0

     # Company
    companies = [col.replace("Company_", "") for col in model_columns if col.startswith("Company_")]
    print("\nAvailable Companies: ")
    for i, comp in enumerate(companies):
        print(f"{i+1}. {comp}")
