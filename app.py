"""A simple Streamlit interface for saved recommendations and results."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from run_all_eval import MODELS, load_models, predict
from catalog_icons import item_product


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def read_artifact(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


@st.cache_data
def item_ids():
    encoders = joblib.load(ROOT / "artifacts/encoders.joblib")
    return encoders["inverse_item_map"]


@st.cache_data
def catalog_names():
    ids = item_ids()
    return [(int(item), item_product(item, ids)[0]) for item in ids]


def add_item(item):
    st.session_state.clicks.append(item)


def remove_last():
    if st.session_state.clicks:
        st.session_state.clicks.pop()


def clear_session():
    st.session_state.clicks = []


def reset_page():
    st.session_state.catalog_page = 0


st.set_page_config(page_title="Session Recommendation", layout="wide")
st.title("Session-Based Next-Item Recommendation")
page = st.sidebar.radio(
    "Section", ["Overview", "Data exploration", "Recommendations", "Model comparison"]
)

if page == "Overview":
    st.header("Dataset overview")
    stats = read_artifact("clean_stats.json")
    st.subheader("Full raw data")
    st.write(f"Clicks: {stats['before']['rows']:,}")
    st.subheader("Clean retained sample")
    for column, key in zip(st.columns(3), ["rows", "sessions", "items"]):
        column.metric(key.title(), f"{stats['after'][key]:,}")

elif page == "Data exploration":
    st.header("Data exploration")
    plots = {
        "Missing values and duplicates": "missing_duplicates_before_after.png",
        "Session lengths": "session_length_distribution.png",
        "Item popularity": "item_frequency_long_tail.png",
        "Time difference before and after scaling": "time_diff_histograms.png",
        "Browsing activity by weekday and hour (UTC)": "browsing_activity_heatmap.png",
    }
    for title, filename in plots.items():
        path = ROOT / "assets" / filename
        if path.exists():
            st.subheader(title)
            st.image(str(path))
            if filename == "browsing_activity_heatmap.png":
                st.caption("Training clicks in UTC. Gray rows fall outside the training date range.")
        else:
            st.info(f"Run the preparation notebook to create {filename}.")

elif page == "Recommendations":
    st.header("Session recommendations")
    st.caption("Build a session, then explore recommendations from each model.")
    try:
        ids = item_ids()
    except FileNotFoundError:
        st.info("Prepare the data and build the local models first.")
        st.stop()
    if "clicks" not in st.session_state:
        st.session_state.clicks = []
    if "catalog_page" not in st.session_state:
        st.session_state.catalog_page = 0

    st.caption("Names and illustrations are examples. Demo model codes include the original ItemID.")
    st.subheader("1. Choose items")
    query = st.text_input("Search by name, model code or ItemID", placeholder="e.g. headphones",
                          on_change=reset_page).strip().lower()
    catalog = catalog_names()
    if query:
        catalog = [row for row in catalog if query in row[1].lower()]

    page_size = 8
    pages = max(1, (len(catalog) + page_size - 1) // page_size)
    current = min(st.session_state.catalog_page, pages - 1)
    st.session_state.catalog_page = current
    left, middle, right = st.columns([1, 2, 1])
    left.button("Previous", disabled=current == 0,
                on_click=lambda: setattr(st.session_state, "catalog_page", current - 1))
    middle.caption(f"Page {current + 1} of {pages} · {len(catalog):,} items")
    right.button("Next", disabled=current >= pages - 1,
                 on_click=lambda: setattr(st.session_state, "catalog_page", current + 1))
    if not catalog:
        st.info("No items match this search.")
    visible = catalog[current * page_size:(current + 1) * page_size]
    for start in range(0, len(visible), 4):
        for column, (item, name) in zip(st.columns(4), visible[start:start + 4]):
            with column.container(border=True):
                _, svg = item_product(item, ids)
                st.image(svg, width=72)
                st.markdown(f"**{name}**")
                st.button("Add", key=f"add_{item}", use_container_width=True,
                          on_click=add_item, args=(item,))

    prefix = list(st.session_state.clicks)
    st.subheader("2. Your session")
    if not prefix:
        st.info("Click an icon to add an item to your session.")
        st.stop()
    st.write(" → ".join(item_product(item, ids)[0] for item in prefix))
    left, right = st.columns(2)
    left.button("Remove Last", on_click=remove_last)
    right.button("Clear Session", on_click=clear_session)

    try:
        models = get_models()
    except FileNotFoundError:
        st.info("Build the local models before viewing recommendations.")
        st.stop()
    # Browsing the catalog should not rerun every model for an unchanged session.
    if st.session_state.get("prediction_prefix") != prefix:
        st.session_state.predictions = {name: predict(name, prefix, models) for name in MODELS}
        st.session_state.prediction_prefix = prefix

    st.subheader("3. Recommended items")
    st.caption("Select a model tab to compare its top recommendations.")
    for tab, name in zip(st.tabs(MODELS), MODELS):
        with tab:
            ranked = st.session_state.predictions[name]
            if ranked is None:
                st.info("Checkpoint unavailable.")
                continue
            for start in range(0, len(ranked), 5):
                for offset, column in enumerate(st.columns(5)):
                    position = start + offset
                    if position >= len(ranked):
                        break
                    item = ranked[position]
                    product_name, svg = item_product(item, ids)
                    with column.container(border=True):
                        st.caption(f"Rank {position + 1}")
                        st.image(svg, width=64)
                        st.markdown(f"**{product_name}**")

else:
    st.header("Model comparison")
    results = read_artifact("metrics.json")
    table = pd.DataFrame({
        name: {key: row[key] for key in ("Recall@10", "MRR@10", "NDCG@10", "avg_ms")}
        for name, row in results.items()
    }).T
    st.dataframe(table)
    st.bar_chart(table[["Recall@10", "MRR@10", "NDCG@10"]])
    for title, filename in {
        "Performance by prefix length": "performance_by_prefix_length.png",
        "Accuracy vs inference time": "accuracy_vs_inference_time.png",
    }.items():
        st.subheader(title)
        path = ROOT / "assets" / filename
        if path.exists():
            st.image(str(path))
        else:
            st.info("Run python src/plot_metrics.py to generate this plot.")
