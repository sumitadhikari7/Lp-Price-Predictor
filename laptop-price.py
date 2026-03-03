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
    data["Touchscreen"] = int(input("Touchscreen (1 = Yes, 0 = No): "))
    data["Ips"] = int(input("IPS Display (1 = Yes, 0 = No): "))
    data["ppi"] = float(input("PPI: "))
    data["HDD"] = int(input("HDD (GB): "))
    data["SSD"] = int(input("SSD (GB): "))

