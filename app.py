import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dashboard import (
    MODELS,
    catalog,
    comparison_figure,
    eda_figures,
    exploration,
    metrics,
    recommend,
)
from product_art import item_image, item_label, product_art

st.set_page_config(page_title="Session Recommender", layout="wide")
st.markdown(
    """
<style>
.block-container {max-width: 1450px; padding-top: 2rem}
[data-testid="stMetric"] {background: rgba(82,105,181,.10); padding: 14px; border-radius: 12px}
</style>
""",
    unsafe_allow_html=True,
)

st.title("Session Recommendation Lab")
page = st.sidebar.radio(
    "Dashboard", ["Overview", "Data exploration", "Recommendations", "Model comparison"]
)
summary = exploration()
results = metrics()


def cards(items):
    for start in range(0, len(items), 4):
        for column, item in zip(st.columns(4), items[start : start + 4]):
            with column.container(border=True):
                image = item_image(item)
                if image:
                    st.image(image, width="stretch")
                else:
                    st.image(product_art(item)[1], width="stretch")
                st.caption(item_label(item))


if page == "Overview":
    st.subheader("Dataset overview")
    if summary:
        for col, key in zip(st.columns(3), ["rows", "sessions", "items"]):
            col.metric(key.title(), f"{summary['clean'][key]:,}")
    else:
        st.info("Run the preparation notebook to create EDA summaries.")
    st.subheader("Pipeline status")
    for name in [
        "eda_summary.json",
        "mining_models.joblib",
        "sknn.joblib",
        "gru4rec.pt",
        "srsan.pt",
        "metrics.json",
    ]:
        st.write(
            ("Available · " if (ROOT / "artifacts" / name).exists() else "Missing · ")
            + name
        )
elif page == "Data exploration":
    st.subheader("Explore the dataset")
    if summary:
        stage = st.radio(
            "Dataset",
            ["raw", "clean"],
            format_func=lambda x: {
                "raw": "Full raw dataset",
                "clean": "Clean retained sample",
            }[x],
            horizontal=True,
        )
        st.caption("The clean sample includes filtering and 1/64 session sampling.")
        figures = eda_figures({stage: summary[stage]})
        for figure in figures.values():
            st.plotly_chart(figure, width="stretch")
        st.metric("Exact duplicate rows", summary[stage]["exact_duplicates"])
    else:
        st.info("Run the preparation notebook to create EDA summaries.")
    for name in [
        "matched_sessions.png",
        "compare_lengths.png",
        "compare_categories.png",
        "compare_activity.png",
        "retained_clicks.png",
        "standardized_features.png",
        "time_diff_histograms.png",
        "hour_weekday_heatmap.png",
        "transition_top30.png",
    ]:
        path = ROOT / "assets" / name
        if path.exists():
            with st.expander(name.replace("_", " ").replace(".png", "").title()):
                st.image(str(path))
elif page == "Recommendations":
    labels = catalog()
    if not labels:
        st.info("Run the local model scripts first.")
    else:
        choices = list(labels)[:500]
        selected = st.multiselect(
            "Choose items in browsing order",
            choices,
            max_selections=5,
            format_func=lambda i: item_label(i),
        )
        st.caption(
            "Illustrative product images. YooChoose does not provide real product names or photos."
        )
        if len(selected) >= 2:
            predictions = recommend(selected)
            tabs = st.tabs(MODELS)
            for tab, model in zip(tabs, MODELS):
                with tab:
                    if predictions[model] is None:
                        st.info("Model checkpoint unavailable.")
                    else:
                        cards(predictions[model])
        else:
            st.info("Select at least two items to compare recommendations.")
else:
    st.subheader("Model comparison")
    if results:
        rows = [
            {
                "Model": name,
                **{k: v for k, v in values.items() if not isinstance(v, dict)},
            }
            for name, values in results.items()
        ]
        table = pd.DataFrame(rows)
        st.dataframe(table, width="stretch")
        st.plotly_chart(comparison_figure(results), use_container_width=True)
        model = st.selectbox("Prefix breakdown", list(results))
        breakdown = [
            {"Prefix length": k, **v}
            for k, v in results[model].items()
            if isinstance(v, dict)
        ]
        if breakdown:
            st.dataframe(pd.DataFrame(breakdown), width="stretch")
    else:
        st.info("Run python src/run_all_eval.py first.")
