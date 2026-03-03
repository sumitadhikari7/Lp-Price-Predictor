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
    
    comp_choice = int(input("Enter Selected Number: "))
    selected_company = companies[comp_choice -1]
    data[f"Company_{selected_company}"] = 1

    # Type
    types = [col.replace("TypeName_", "") for col in model_columns if col.startswith("TypeName_")]
    print("\nAvailable Types")
    for i, t in enumerate(types):
        print(f"{i+1}. {t}")
    
    type_choice = int(input("Enter Selected Number: "))
    selected_type = types[type_choice-1]
    data[f"TypeName_{selected_type}"] = 1

    # Enter Operating System
    os_list = [col.replace("OpSys_", "") for col in model_columns if col.startswith("OpSys_")]
    print("\nAvailable OS: ")
    for i, os in enumerate(os_list):
        print(f"{i+1}. {os}")
    
    os_choice = int(input("Enter Selected Number: "))
    selected_os = os_list[os_choice-1]
    data[f"OpSys_{selected_os}"] = 1