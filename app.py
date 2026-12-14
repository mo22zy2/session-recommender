#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Streamlit interface for the session-based recommender.

Pages: Data & cleaning | Exploration | Session recommender | Method comparison | About

Run with:
    streamlit run app.py
"""
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(BASE, "data", "processed")
REPORTS = os.path.join(BASE, "reports")
FIG = os.path.join(REPORTS, "figures")

st.set_page_config(page_title="Session Recommender", page_icon="🛒", layout="wide")
sns.set_theme(style="whitegrid")


# --------------------------------------------------------------------- loading
@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def exists(*parts):
    return os.path.exists(os.path.join(*parts))


def missing_artifacts():
    needed = {
        "stats.json": exists(PROC, "stats.json"),
        "cleaning_report.csv": exists(PROC, "cleaning_report.csv"),
        "sessions_test.pkl": exists(PROC, "sessions_test.pkl"),
        "recommendations.pkl": exists(PROC, "recommendations.pkl"),
        "reports/results.csv": exists(REPORTS, "results.csv"),
    }
    return [name for name, ok in needed.items() if not ok]


# ------------------------------------------------------------ 1. data & cleaning
def page_data():
    st.title("Data & cleaning")
    st.caption("Yoochoose clicks (RecSys Challenge 2015). Raw data is never modified; "
               "every cleaning step is recorded.")

    stats = load_json(os.path.join(PROC, "stats.json"))
    raw, clean = stats["raw"], stats["cleaned"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw clicks", f"{raw['raw_rows']:,}")
    c2.metric("Cleaned clicks", f"{clean['rows']:,}",
              f"-{100 * (1 - clean['rows'] / raw['raw_rows']):.1f}%")
    c3.metric("Items kept", f"{clean['items']:,}",
              f"of {raw['raw_items']:,}")
    c4.metric("Sessions (cleaned)", f"{clean['sessions']:,}")
    st.caption(f"Date range: {raw['date_min']} → {raw['date_max']}")

    st.subheader("Audit of the raw file")
    st.write(
        f"- rows with nulls/invalid fields: **{raw['null_rows']:,}**\n"
        f"- exact duplicate clicks: **{raw['exact_dup_rows']:,}**\n"
        f"- distinct raw categories: **{raw['raw_categories']}** "
        f"(a malformed `S` value exists in the category column)\n"
    )

    st.subheader("Cleaning stages")
    report = load_csv(os.path.join(PROC, "cleaning_report.csv"))
    st.dataframe(
        report[["stage", "rows_before", "rows_after", "rows_removed",
                "sessions_before", "sessions_after", "items_before", "items_after"]],
        use_container_width=True, hide_index=True,
    )

    if exists(FIG, "06_raw_vs_cleaned_counts.png"):
        st.image(os.path.join(FIG, "06_raw_vs_cleaned_counts.png"),
                 caption="Raw vs cleaned counts", width=520)


# ----------------------------------------------------------------- 2. exploration
FIGURE_CAPTIONS = {
    "01_raw_session_length.png": "Raw session lengths",
    "02_raw_item_frequency.png": "Raw item popularity (long tail)",
    "03_raw_clicks_per_day.png": "Raw clicks per day",
    "04_raw_top_items.png": "Raw top-20 items",
    "05_raw_categories.png": "Raw category values",
    "06_raw_vs_cleaned_counts.png": "Raw vs cleaned counts",
    "07_clean_session_length.png": "Cleaned session lengths",
    "08_clean_item_frequency.png": "Cleaned item popularity",
    "09_clean_clicks_per_day.png": "Cleaned clicks per day",
    "10_clean_top_items.png": "Cleaned top-20 items",
    "11_clean_repeat_items.png": "Repeat vs new clicks in a session",
    "12_clean_session_duration.png": "Session duration",
    "13_train_test_split.png": "Time-based train/test split",
}


def page_exploration():
    st.title("Exploration")
    st.caption("Visuals of the raw data and of the prepared data. Regenerate with "
               "`python src/eda.py`.")

    if not os.path.isdir(FIG) or not os.listdir(FIG):
        st.warning("No figures yet - run `python src/eda.py` first.")
        return

    stats = load_json(os.path.join(PROC, "stats.json"))
    st.subheader("After preparation")
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg session length", f"{stats['cleaned']['avg_session_len']:.1f}")
    c2.metric("Median session length", f"{stats['cleaned']['median_session_len']:.0f}")
    c3.metric("Repeat-click share", f"{100 * stats['cleaned']['repeat_rate']:.1f}%")

    files = sorted(f for f in os.listdir(FIG) if f.endswith(".png"))
    raw_files = [f for f in files if f.startswith(("01", "02", "03", "04", "05"))]
    clean_files = [f for f in files if f not in raw_files]

    for title, group in (("Raw data", raw_files), ("Prepared data", clean_files)):
        st.subheader(title)
        cols = st.columns(2)
        for i, f in enumerate(group):
            with cols[i % 2]:
                st.image(os.path.join(FIG, f),
                         caption=FIGURE_CAPTIONS.get(f, f), use_container_width=True)


# ---------------------------------------------------------- 3. session recommender
@st.cache_resource
def live_models(n_sessions=8000, n_mining=4000):
    """Small in-memory models for interactive exploration (CPU only)."""
    from recommenders import build_all
    train = load_pickle(os.path.join(PROC, "sessions_train.pkl"))
    seqs = train["items"].tolist()[:n_sessions]
    return build_all(seqs, mining_sessions=seqs[:n_mining], verbose=False)


def page_recommend():
    st.title("Session recommender")
    st.caption("Top-10 next-item recommendations for a session prefix.")

    if not exists(PROC, "sessions_test.pkl") or not exists(PROC, "recommendations.pkl"):
        st.warning("Run `python src/data_pipeline.py` and `python src/evaluate.py` first.")
        return

    test = load_pickle(os.path.join(PROC, "sessions_test.pkl"))
    recs = load_pickle(os.path.join(PROC, "recommendations.pkl"))

    mode = st.radio("Session source", ["Pick a test session", "Type a custom session"],
                    horizontal=True)

    if mode == "Pick a test session":
        options = test["session_id"].tolist()
        sid = st.selectbox("Test session", options, index=0)
        items = list(test.loc[test["session_id"] == sid, "items"].iloc[0])
        st.write("Session clicks:", " → ".join(map(str, items)))
        target = items[-1]
        st.caption(f"Next item to predict (held out): **{target}**")

        methods = [m for m in recs if recs[m]]
        cols = st.columns(len(methods))
        for col, m in zip(cols, methods):
            col.subheader(m.replace("_", " ").upper())
            top = recs[m].get(int(sid), [])
            if not top:
                col.info("no prediction stored")
            for rank, item in enumerate(top[:10], 1):
                col.write(f"{rank}. item **{item}**"
                          + (" ✅" if item == target else ""))

    else:
        text = st.text_input("Item ids separated by commas",
                             "1, 5, 12, 30")
        try:
            prefix = [int(t) for t in text.split(",") if t.strip()]
        except ValueError:
            st.error("Use integer item ids, e.g. `1, 5, 12`")
            return
        st.write("Prefix:", " → ".join(map(str, prefix)))
        with st.spinner("fitting small CPU models on a training sample ..."):
            models = live_models()
        cols = st.columns(len(models))
        for col, (name, model) in zip(cols, models.items()):
            col.subheader(name.upper())
            for rank, item in enumerate(model.recommend(prefix, k=10), 1):
                col.write(f"{rank}. item **{item}**")


# ------------------------------------------------------------- 4. comparison
def page_comparison():
    st.title("Method comparison")
    st.caption("Same test sessions, top-k metrics. The DL row comes from "
               "`notebooks/colab_sr_san.ipynb`.")
    if not exists(REPORTS, "results.csv"):
        st.warning("No results yet - run `python src/evaluate.py` first.")
        return
    results = load_csv(os.path.join(REPORTS, "results.csv")).set_index("method")
    st.dataframe(results.style.format("{:.4f}", subset=[
        c for c in results.columns if results[c].dtype.kind == "f"]),
        use_container_width=True)

    metric = st.selectbox("Metric", ["HR@10", "MRR@10", "NDCG@10", "HR@20", "MRR@20"])
    fig, ax = plt.subplots(figsize=(7, 4))
    results[metric].sort_values().plot.barh(ax=ax, color=sns.color_palette("deep"))
    ax.set(xlabel=metric, ylabel="", title=f"{metric} by method")
    st.pyplot(fig)

    st.subheader("How to read the metrics")
    st.markdown(
        "- **HR@10** – share of sessions where the true next item is in the top 10\n"
        "- **MRR@10** – average 1/rank of the true item\n"
        "- **NDCG@10** – rank-discounted hit score\n"
        "- **coverage@10** – how many catalogue items are ever recommended"
    )


# ------------------------------------------------------------------- 5. about
def page_about():
    st.title("About")
    st.markdown(
        "Session-based next-item recommendation on the "
        "[Yoochoose](https://zenodo.org/records/7412233) dataset "
        "(RecSys Challenge 2015).\n\n"
        "**Methods compared**\n"
        "- Popularity\n"
        "- First-order Markov chain\n"
        "- PrefixSpan sequential pattern mining\n"
        "- SR-SAN (self-attention network) – trained on Google Colab\n\n"
        "**Reference**\n"
        "Session-based Recommendation with Self-Attention Networks "
        "([arXiv:2102.01922](https://arxiv.org/abs/2102.01922))\n\n"
        "**Interface** Streamlit · **Repo** "
        "[mo22zy2/session-recommender](https://github.com/mo22zy2/session-recommender)"
    )


# -------------------------------------------------------------------- routing
missing = missing_artifacts()
PAGES = {
    "Data & cleaning": page_data,
    "Exploration": page_exploration,
    "Session recommender": page_recommend,
    "Method comparison": page_comparison,
    "About": page_about,
}

with st.sidebar:
    st.header("🛒 Session recommender")
    choice = st.radio("Page", list(PAGES))
    if missing:
        st.warning("Missing artifacts:\n\n- " + "\n- ".join(missing)
                   + "\n\nRun the pipeline commands from the README.")

PAGES[choice]()
