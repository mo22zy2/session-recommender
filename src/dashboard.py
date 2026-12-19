"""Shared read-only dashboard functions."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import plotly.graph_objects as go

from recommendation import MODELS, explain, load_bundle, predictions

ROOT = Path(__file__).resolve().parents[1]


def read_json(name):
    path = ROOT / "artifacts" / name
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=1)
def load_models():
    folder = ROOT / "artifacts"
    required = ["mining_models.joblib", "sknn.joblib", "n_items.json", "encoders.joblib"]
    if not all((folder / name).exists() for name in required):
        return None
    return load_bundle()


def catalog():
    models = load_models()
    if not models:
        return {}
    mining, n = models["mining"], models["n"]
    ordered = [int(i) for i, _ in mining["popularity"].most_common()]
    known = set(ordered)
    ordered += [i for i in range(1, n + 1) if i not in known]
    return {item: rank for rank, item in enumerate(ordered, 1)}


def recommend(prefix):
    models = load_models()
    if not models or not prefix:
        return {}
    n = models["n"]
    if any(not isinstance(i, int) or not 1 <= i <= n for i in prefix):
        raise ValueError("Select valid catalog items.")
    return predictions(models, prefix)


def explanation(name, prefix, item):
    models = load_models()
    return explain(models, name, prefix, item) if models else ""


def metrics():
    values = read_json("metrics.json")
    if "SKNN" in values:
        values["Session-KNN"] = values.pop("SKNN")
    return values


def exploration():
    return read_json("eda_summary.json")


def eda_figures(summary):
    figures = {}
    for key, title in [("lengths", "Session length"), ("categories", "Top categories"),
                       ("missing", "Missing values by column")]:
        fig = go.Figure()
        for stage, data in summary.items():
            values = data[key]
            fig.add_bar(name=stage.title(), x=list(values), y=list(values.values()))
        fig.update_layout(title=title, barmode="group", template="plotly_white")
        figures[key] = fig
    for key, title in [("hour", "Clicks by hour"), ("weekday", "Clicks by weekday"),
                       ("popularity", "Item popularity rank")]:
        fig = go.Figure()
        for stage, data in summary.items():
            values = data[key]
            fig.add_scatter(name=stage.title(), y=values, mode="lines")
        fig.update_layout(title=title, template="plotly_white")
        if key == "popularity":
            fig.update_yaxes(type="log")
        figures[key] = fig
    fig = go.Figure(go.Bar(
        x=[stage.title() for stage in summary],
        y=[data["exact_duplicates"] for data in summary.values()],
    ))
    fig.update_layout(title="Exact duplicate rows", template="plotly_white")
    figures["duplicates"] = fig
    if "raw" in summary and "clean" in summary:
        raw_count = summary["raw"]["rows"]
        clean_count = summary["clean"]["rows"]
        fig = go.Figure(go.Bar(
            x=["Retained", "Removed or sampled out"],
            y=[100 * clean_count / max(1, raw_count),
               100 * (raw_count - clean_count) / max(1, raw_count)],
        ))
        fig.update_layout(title="Share of full raw clicks (%)", template="plotly_white")
        figures["retained"] = fig
    return figures


def comparison_figure(values):
    fig = go.Figure()
    for key in ["Recall@10", "MRR@10", "Recall@5", "MRR@5", "NDCG@10", "Precision@10"]:
        names = [name for name, row in values.items() if key in row]
        if names:
            fig.add_bar(name=key, x=names, y=[values[name][key] for name in names])
    fig.update_layout(title="Model quality", barmode="group", template="plotly_white")
    return fig
