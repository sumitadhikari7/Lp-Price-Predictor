"""Feature engineering and estimators shared by the notebook and dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent
PRICE_COLUMN = "Price_euros"
RANDOM_STATE = 42
LINEAR = "Log-linear baseline"
FOREST = "Random forest baseline"
BOOSTED = "Gradient boosting"

# Selected by the grouped cross-validation in model-train.ipynb.
BOOSTED_SETTINGS = {"max_iter": 350, "max_leaf_nodes": 12, "l2_regularization": 8.0}

RESOLUTION_PATTERN = r"(\d+)\s*x\s*(\d+)"
STORAGE_PATTERN = (
    r"(?P<size>\d+(?:\.\d+)?)\s*(?P<unit>GB|TB)\s*(?P<type>SSD|HDD|Flash Storage|Hybrid)"
)


def load_listings(data_dir=DATA_DIR):
    listings = pd.read_csv(data_dir / "laptop_price.csv", index_col=0)
    return listings.drop(columns="laptop_ID").drop_duplicates()


def prepare_laptops(laptops):
    # Use row positions to aggregate drives even when the input index repeats.
    original_index = laptops.index
    laptops = laptops.reset_index(drop=True)
    features = laptops[["Company", "TypeName", "OpSys"]].copy()
    product = laptops["Product"].str.lower().str.strip()
    features["Product_series"] = product.str.extract(r"^([a-z]+|\d+)", expand=False)
    features["Inches"] = pd.to_numeric(laptops["Inches"])
    features["Ram_gb"] = pd.to_numeric(laptops["Ram"].str.removesuffix("GB"))
    features["Weight_kg"] = pd.to_numeric(laptops["Weight"].str.removesuffix("kg"))

    screen = laptops["ScreenResolution"].str.lower()
    resolution = screen.str.extract(RESOLUTION_PATTERN).astype(float)
    width, height = resolution[0], resolution[1]
    features["Ppi"] = np.hypot(width, height) / features["Inches"]
    features["Pixels"] = width * height
    features["Touchscreen"] = screen.str.contains("touchscreen").astype(int)
    features["Ips"] = screen.str.contains(r"\bips\b").astype(int)
    features["Retina"] = screen.str.contains("retina").astype(int)

    cpu = laptops["Cpu"].str.lower().str.strip()
    features["Cpu_model"] = cpu.str.replace(r"\s+\d+(?:\.\d+)?\s*ghz$", "", regex=True)
    features["Cpu_family"] = cpu.str.extract(r"^(intel core \w+|\w+ \w+)", expand=False)
    features["Cpu_ghz"] = cpu.str.extract(r"(\d+(?:\.\d+)?)\s*ghz$", expand=False).astype(float)
    intel_core = features["Cpu_model"].str.extract(r"^intel core \w+ (\d)[\dy]\d{2}([a-z]*)$")
    features["Intel_core_generation"] = intel_core[0].astype(float)
    features["Intel_core_suffix"] = intel_core[1].fillna("other")

    gpu = laptops["Gpu"].str.lower().str.strip()
    features["Gpu_model"] = gpu
    features["Gpu_family"] = gpu.str.extract(
        r"^(nvidia geforce (?:gtx|gt|mx)|amd radeon (?:pro|rx|r[2-9])|"
        r"intel (?:hd|uhd|iris)|\w+ \w+)",
        expand=False,
    )
    features["Gpu_number"] = gpu.str.extract(r"(\d{3,4})", expand=False).astype(float)

    drives = laptops["Memory"].str.extractall(STORAGE_PATTERN)
    drives["gb"] = drives["size"].astype(float) * drives["unit"].map({"GB": 1, "TB": 1000})
    storage = drives.groupby([drives.index.get_level_values(0), "type"])["gb"].sum().unstack(fill_value=0)
    storage = storage.reindex(
        index=features.index, columns=["SSD", "HDD", "Flash Storage", "Hybrid"], fill_value=0
    )
    storage.columns = ["SSD_gb", "HDD_gb", "Flash_storage_gb", "Hybrid_gb"]
    features = features.join(storage)

    categorical = features.select_dtypes(exclude="number").columns
    features[categorical] = features[categorical].astype("category")
    features.index = original_index
    return features


def load_legacy_features(listings, data_dir=DATA_DIR):
    legacy = pd.read_csv(data_dir / "Laptop-Price-Preprocessed.csv", index_col=0)
    legacy = legacy.reindex(listings.index)
    if not legacy[PRICE_COLUMN].equals(listings[PRICE_COLUMN]):
        raise ValueError("The two CSV files must contain matching listings and prices.")

    features = legacy.drop(columns=PRICE_COLUMN)
    features["X_res"] = features["X_res"].replace(4, 3840)
    features["ppi"] = np.hypot(features["X_res"], features["Y_res"]) / features["Inches"]
    return features


def grouped_holdout(listings):
    product = listings["Product"].str.lower().str.partition("(")[0].str.strip()
    groups = listings["Company"].str.lower().str.strip() + " / " + product
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_rows, test_rows = next(split.split(listings, groups=groups))
    return groups, train_rows, test_rows


def make_baselines():
    scale_columns = ["Ram", "Weight", "SSD", "HDD", "Inches", "ppi", "X_res", "Y_res"]
    scale = ColumnTransformer([("numeric", StandardScaler(), scale_columns)], remainder="passthrough")
    return {
        LINEAR: TransformedTargetRegressor(
            regressor=make_pipeline(scale, LinearRegression()),
            func=np.log,
            inverse_func=np.exp,
        ),
        FOREST: RandomForestRegressor(
            n_estimators=250, max_depth=12, random_state=RANDOM_STATE, n_jobs=2
        ),
    }


def make_boosted_model():
    return TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(
            categorical_features="from_dtype",
            learning_rate=0.06,
            early_stopping=False,
            random_state=RANDOM_STATE,
            **BOOSTED_SETTINGS,
        ),
        func=np.log,
        inverse_func=np.exp,
    )


def score_predictions(prices, predictions):
    return pd.DataFrame.from_dict(
        {
            name: {
                "MAE (€)": mean_absolute_error(prices, predicted),
                "RMSE (€)": root_mean_squared_error(prices, predicted),
                "R²": r2_score(prices, predicted),
            }
            for name, predicted in predictions.items()
        },
        orient="index",
    ).sort_values("MAE (€)")
