"""Streamlit dashboard for the laptop price predictor."""

import math
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from laptop_model import (
    BOOSTED,
    PRICE_COLUMN,
    RESOLUTION_PATTERN,
    STORAGE_PATTERN,
    grouped_holdout,
    load_legacy_features,
    load_listings,
    make_baselines,
    make_boosted_model,
    prepare_laptops,
    score_predictions,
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


@st.cache_resource(show_spinner="Training the price model and comparing the baselines…")
def load_dashboard():
    listings = load_listings()
    prices = listings[PRICE_COLUMN]
    features = prepare_laptops(listings)
    legacy_features = load_legacy_features(listings)
    groups, train, test = grouped_holdout(listings)

    with threadpool_limits(limits=2):
        boosted = make_boosted_model().fit(features.iloc[train], prices.iloc[train])
        predictions = {BOOSTED: boosted.predict(features.iloc[test])}
        for name, baseline in make_baselines().items():
            baseline.fit(legacy_features.iloc[train], prices.iloc[train])
            predictions[name] = baseline.predict(legacy_features.iloc[test])
        predictor = clone(boosted).fit(features, prices)

    scores = score_predictions(prices.iloc[test], predictions)
    holdout = listings.iloc[test]
    evaluation = pd.DataFrame(
        {
            "Laptop": holdout["Company"] + " " + holdout["Product"],
            "Actual (€)": prices.iloc[test],
            "Predicted (€)": predictions[BOOSTED],
        }
    )
    return listings, predictor, scores, evaluation, groups.iloc[test].nunique()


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


def comparison_chart(prices, estimate):
    domain = [0, max(prices.max(), estimate) * 1.05]
    counts, edges = np.histogram(prices, bins=16, range=tuple(domain))
    bins = pd.DataFrame({"Start": edges[:-1], "End": edges[1:], "Listings": counts})
    histogram = alt.Chart(bins).mark_bar(
        color="#385873", cornerRadiusTopLeft=3, cornerRadiusTopRight=3
    ).encode(
        x=alt.X("Start:Q", title="Listing price (€)", scale=alt.Scale(domain=domain)),
        x2="End:Q",
        y=alt.Y("Listings:Q", scale=alt.Scale(domain=[0, counts.max() * 1.08])),
        y2=alt.datum(0),
        tooltip=[
            alt.Tooltip("Start:Q", title="From (€)", format=",.0f"),
            alt.Tooltip("End:Q", title="To (€)", format=",.0f"),
            alt.Tooltip("Listings:Q"),
        ],
    )
    marker = alt.Chart(pd.DataFrame({"Estimate": [estimate]})).mark_rule(
        color=ACCENT, strokeWidth=2,
    ).encode(x="Estimate:Q", tooltip=alt.Tooltip("Estimate:Q", title="Your estimate (€)", format=",.2f"))
    return (histogram + marker).properties(height=180)


def evaluation_chart(evaluation):
    maximum = evaluation[["Actual (€)", "Predicted (€)"]].max().max() * 1.04
    scale = alt.Scale(domain=[0, maximum])
    diagonal = alt.Chart(pd.DataFrame({"Actual (€)": [0, maximum], "Predicted (€)": [0, maximum]}))
    diagonal = diagonal.mark_line(color="#8DA8BB", strokeDash=[5, 5]).encode(
        x="Actual (€):Q", y="Predicted (€):Q"
    )
    points = alt.Chart(evaluation).mark_circle(color=ACCENT, opacity=0.64, size=52).encode(
        x=alt.X("Actual (€):Q", title="Actual price (€)", scale=scale),
        y=alt.Y("Predicted (€):Q", title="Predicted price (€)", scale=scale),
        tooltip=[
            alt.Tooltip("Laptop:N"),
            alt.Tooltip("Actual (€):Q", format=",.2f"),
            alt.Tooltip("Predicted (€):Q", format=",.2f"),
        ],
    )
    return (diagonal + points).properties(height=320).interactive()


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
    comparable = listings.loc[listings["TypeName"].eq(specs["TypeName"]), PRICE_COLUMN]
    with result_column, st.container(border=True, key="estimate"):
        st.metric("Estimated price", f"€{estimate:,.0f}")
        st.text(f'{specs["Company"]} {specs["Product"]}')
        st.caption(f'{specs["Ram"].removesuffix("GB")} GB RAM · {specs["Inches"]:g}″ display · {specs["Memory"]}')
        st.divider()
        st.markdown("**Prices for this laptop type**")
        st.caption(
            f'{len(comparable):,} listings in the {specs["TypeName"].lower()} category. '
            "The mint line marks your estimate."
        )
        st.altair_chart(comparison_chart(comparable, estimate), width="stretch")
        st.caption(f"Median listing price for this type · €{comparable.median():,.0f}")


def render_performance(scores, evaluation, group_count):
    st.subheader("Holdout results")
    st.caption(f"{len(evaluation):,} held-out listings across {group_count} laptop models")
    mae, rmse, r2 = st.columns(3)
    boosted = scores.loc[BOOSTED]
    mae.metric("Mean absolute error", f'€{boosted["MAE (€)"]:,.2f}', border=True)
    rmse.metric("Root mean squared error", f'€{boosted["RMSE (€)"]:,.2f}', border=True)
    r2.metric("R²", f'{boosted["R²"]:.3f}', border=True)

    chart_column, score_column = st.columns([1.32, 1], gap="large")
    with chart_column, st.container(border=True):
        st.markdown("**Actual vs. predicted prices**")
        st.caption("Each point is a held-out listing. The dashed line represents exact predictions.")
        st.altair_chart(evaluation_chart(evaluation), width="stretch")
    with score_column, st.container(border=True):
        st.markdown("**Model comparison**")
        st.dataframe(
            scores.rename_axis("Model").reset_index(),
            hide_index=True,
            column_config={
                "MAE (€)": st.column_config.NumberColumn(format="€%.2f"),
                "RMSE (€)": st.column_config.NumberColumn(format="€%.2f"),
                "R²": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption("The evaluation keeps listings for each laptop model together. Price estimates use a model fitted on all listings.")


def main():
    st.set_page_config(page_title="Laptop price predictor", page_icon="💻", layout="wide")
    st.html("""
        <style>
        .block-container {max-width: 1200px; padding: 2.75rem 2.5rem 3rem;}
        [data-testid="stFormSubmitButton"] button {color: #10222a; font-weight: 650;}
        .st-key-estimate {
            background: radial-gradient(ellipse at right top, #1b3a3e 0%, #13212e 63%);
            border-color: #35545c;
        }
        .st-key-estimate [data-testid="stMetricValue"] {
            color: #6debd0;
            font-size: clamp(2.6rem, 5vw, 4rem);
            font-weight: 650;
            letter-spacing: -0.06em;
        }
        @media (max-width: 650px) {
            .block-container {padding: 1.5rem 1rem 2rem;}
        }
        </style>
    """)
    st.title("Laptop price predictor")
    st.caption("Estimate a price in euros from laptop specifications and see how the model performs.")

    listings, predictor, scores, evaluation, group_count = load_dashboard()
    prediction, performance = st.tabs(["Predict price", "Model performance"])
    with prediction:
        render_prediction(listings, predictor)
    with performance:
        render_performance(scores, evaluation, group_count)


if __name__ == "__main__":
    main()
