"""Streamlit dashboard for the laptop price predictor."""

import math
import re

import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from laptop_model import (
    PRICE_COLUMN,
    RESOLUTION_PATTERN,
    STORAGE_PATTERN,
    load_listings,
    make_boosted_model,
    prepare_laptops,
)

ACCENT = "#6DEBD0"
DEFAULT_SPECS = {
    "Company": "Acer",
    "Product": "Aspire 5",
    "TypeName": "Notebook",
    "OpSys": "Windows 10",
    "Inches": 15.6,
    "Weight": "1.8kg",
    "Ram": "8GB",
    "Cpu": "Intel Core i5 8250U 1.6GHz",
    "Gpu": "Intel UHD Graphics 620",
    "Memory": "256GB SSD",
    "ScreenResolution": "IPS Panel 1920x1080",
}


@st.cache_resource(show_spinner="Training the price model…")
def load_predictor():
    listings = load_listings()
    features = prepare_laptops(listings)
    with threadpool_limits(limits=2):
        predictor = make_boosted_model().fit(features, listings[PRICE_COLUMN])
    return listings, predictor


def spec_select(label, options, default, *, help=None):
    options = sorted(set(options) | {default}, key=str.casefold)
    return st.selectbox(
        label, options, index=options.index(default), accept_new_options=True, help=help
    )


def laptop_form(listings):
    resolution_options = listings["ScreenResolution"].str.extract(
        f"({RESOLUTION_PATTERN})", expand=True
    )[0]
    with st.form("laptop-specifications"):
        st.subheader("Laptop specifications")

        left, right = st.columns(2)
        with left:
            company = spec_select("Brand", listings["Company"], DEFAULT_SPECS["Company"])
        with right:
            product = st.text_input("Product name", value=DEFAULT_SPECS["Product"])

        left, right = st.columns(2)
        with left:
            types = sorted(listings["TypeName"].unique())
            laptop_type = st.selectbox("Laptop type", types, index=types.index("Notebook"))
        with right:
            operating_system = spec_select("Operating system", listings["OpSys"], "Windows 10")

        left, right = st.columns(2)
        with left:
            cpu = spec_select(
                "Processor", listings["Cpu"], DEFAULT_SPECS["Cpu"],
                help="Include the model and clock speed when available.",
            )
        with right:
            gpu = spec_select("Graphics", listings["Gpu"].str.strip(), DEFAULT_SPECS["Gpu"])

        left, right = st.columns(2)
        with left:
            ram = st.number_input("RAM (GB)", min_value=1, value=8, step=1)
        with right:
            storage = spec_select(
                "Storage", listings["Memory"], DEFAULT_SPECS["Memory"],
                help="Choose a configuration or enter one such as 512GB SSD + 1TB HDD.",
            )

        left, right = st.columns(2)
        with left:
            inches = st.number_input("Display size (in)", min_value=0.1, value=15.6, step=0.1)
        with right:
            weight = st.number_input("Weight (kg)", min_value=0.01, value=1.8, step=0.05)

        resolution = spec_select(
            "Display resolution", resolution_options, "1920x1080",
            help="Enter the width and height in pixels, for example 1920x1080.",
        )
        ips_column, touch_column, retina_column = st.columns(3)
        ips = ips_column.checkbox("IPS panel", value=True)
        touch = touch_column.checkbox("Touchscreen")
        retina = retina_column.checkbox("Retina display")

        submitted = st.form_submit_button("Estimate price", type="primary", width="stretch")

    if not submitted:
        return None

    # Validate custom options before passing them to the shared feature preparation.
    resolution = str(resolution or "").strip().lower().replace("×", "x")
    dimensions = re.fullmatch(RESOLUTION_PATTERN, resolution)
    if not dimensions or any(int(value) == 0 for value in dimensions.groups()):
        raise ValueError("Enter a display resolution such as 1920x1080.")

    storage_types = {kind.lower(): kind for kind in ("SSD", "HDD", "Flash Storage", "Hybrid")}
    drives = []
    for drive in str(storage or "").split("+"):
        match = re.fullmatch(STORAGE_PATTERN, " ".join(drive.split()), flags=re.IGNORECASE)
        if match is None or not 0 < float(match["size"]) < math.inf:
            raise ValueError("Enter storage such as 256GB SSD or 512GB SSD + 1TB HDD.")
        drives.append(f'{match["size"]}{match["unit"].upper()} {storage_types[match["type"].lower()]}')

    specs = {
        "Company": str(company or "").strip(),
        "Product": product.strip(),
        "TypeName": laptop_type,
        "OpSys": str(operating_system or "").strip(),
        "Inches": inches,
        "Weight": f"{weight}kg",
        "Ram": f"{ram}GB",
        "Cpu": str(cpu or "").strip(),
        "Gpu": str(gpu or "").strip(),
        "Memory": " + ".join(drives),
        "ScreenResolution": " ".join(
            label for label, enabled in (
                ("IPS Panel", ips), ("Touchscreen", touch), ("Retina", retina), (resolution, True)
            ) if enabled
        ),
    }
    if not all(specs.values()):
        raise ValueError("Enter a brand, product name, processor, graphics model, and operating system.")
    return specs


def render_prediction(listings, predictor):
    form_column, result_column = st.columns([1.32, 1], gap="large")
    with form_column:
        try:
            submitted = laptop_form(listings)
        except ValueError as error:
            st.error(str(error))
        else:
            if submitted is not None:
                st.session_state["submitted_specs"] = submitted

    specs = st.session_state.get("submitted_specs", DEFAULT_SPECS)
    record = prepare_laptops(pd.DataFrame([specs]))
    estimate = predictor.predict(record)[0]
    with result_column, st.container(border=True, key="estimate"):
        st.metric("Estimated price", f"€{estimate:,.0f}")
        st.text(f'{specs["Company"]} {specs["Product"]}')
        st.caption(f'{specs["Ram"].removesuffix("GB")} GB RAM · {specs["Inches"]:g}″ display · {specs["Memory"]}')


def main():
    st.set_page_config(page_title="Laptop price predictor", page_icon="💻", layout="wide")
    st.title("Laptop price predictor")
    st.caption("Estimate a price in euros from laptop specifications.")

    render_prediction(*load_predictor())


if __name__ == "__main__":
    main()
