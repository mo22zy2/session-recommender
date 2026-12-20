"""Shared read-only dashboard functions."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import plotly.graph_objects as go

from evaluate import top10
from hybrid import blend, gru_scores, weighted_blend
from model_sknn import score_sknn
from model_srsan import load_srsan, score_srsan
from models_mining import score_popularity, score_rules, score_prefixspan
from run_all_eval import load_gru

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "Popularity",
    "Rules",
    "PrefixSpan",
    "Session-KNN",
    "GRU4Rec",
    "SR-SAN",
    "Hybrid",
]


def read_json(name):
    path = ROOT / "artifacts" / name
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=1)
def load_models():
    folder = ROOT / "artifacts"
    required = [
        "mining_models.joblib",
        "sknn.joblib",
        "n_items.json",
        "encoders.joblib",
    ]
    if not all((folder / name).exists() for name in required):
        return None
    mining = joblib.load(folder / required[0])
    sknn = joblib.load(folder / required[1])
    n = read_json("n_items.json")["n_items"]
    gru = load_gru(n)
    san = load_srsan()
    alpha = read_json("hybrid_alpha.json").get("alpha", 0.5)
    return mining, sknn, n, gru, san, alpha


def catalog():
    models = load_models()
    if not models:
        return {}
    mining, _, n, *_ = models
    ordered = [int(i) for i, _ in mining["popularity"].most_common()]
    known = set(ordered)
    ordered += [i for i in range(1, n + 1) if i not in known]
    return {item: rank for rank, item in enumerate(ordered, 1)}


def recommend(prefix):
    models = load_models()
    if not models or not prefix:
        return {}
    mining, sknn, n, gru, san, alpha = models
    if any(not isinstance(i, int) or not 1 <= i <= n for i in prefix):
        raise ValueError("Select valid catalog items.")
    pop = mining["popularity"]
    scores = {
        "Popularity": score_popularity(pop, prefix),
        "Rules": score_rules(mining["rules"], pop, prefix),
        "PrefixSpan": score_prefixspan(mining["patterns"], pop, prefix),
        "Session-KNN": score_sknn(sknn, prefix),
    }
    scores["GRU4Rec"] = gru_scores(gru, prefix, n) if gru is not None else None
    scores["SR-SAN"] = score_srsan(san, prefix, n) if san is not None else None
    if len(prefix) <= 2:
        scores["Hybrid"] = blend(
            scores["Rules"], scores["PrefixSpan"], scores["Session-KNN"]
        )
    elif scores["GRU4Rec"] is not None:
        scores["Hybrid"] = weighted_blend(
            scores["GRU4Rec"], scores["Session-KNN"], alpha
        )
    else:
        scores["Hybrid"] = None
    return {
        name: (
            top10(lambda _, values=values: values, prefix)
            if values is not None
            else None
        )
        for name, values in scores.items()
    }


def metrics():
    values = read_json("metrics.json")
    if "SKNN" in values:
        values["Session-KNN"] = values.pop("SKNN")
    return values


def exploration():
    return read_json("eda_summary.json")


def eda_figures(summary):
    figures = {}
    for key, title in [
        ("lengths", "Session length"),
        ("categories", "Top categories"),
        ("missing", "Missing values by column"),
    ]:
        fig = go.Figure()
        for stage, data in summary.items():
            values = data[key]
            fig.add_bar(name=stage.title(), x=list(values), y=list(values.values()))
        fig.update_layout(title=title, barmode="group", template="plotly_white")
        figures[key] = fig
    for key, title in [
        ("hour", "Clicks by hour"),
        ("weekday", "Clicks by weekday"),
        ("popularity", "Item popularity rank"),
    ]:
        fig = go.Figure()
        for stage, data in summary.items():
            values = data[key]
            fig.add_scatter(name=stage.title(), y=values, mode="lines")
        fig.update_layout(title=title, template="plotly_white")
        if key == "popularity":
            fig.update_yaxes(type="log")
        figures[key] = fig
    fig = go.Figure(
        go.Bar(
            x=[stage.title() for stage in summary],
            y=[data["exact_duplicates"] for data in summary.values()],
        )
    )
    fig.update_layout(title="Exact duplicate rows", template="plotly_white")
    figures["duplicates"] = fig
    if "raw" in summary and "clean" in summary:
        raw_count = summary["raw"]["rows"]
        clean_count = summary["clean"]["rows"]
        fig = go.Figure(
            go.Bar(
                x=["Retained", "Removed or sampled out"],
                y=[
                    100 * clean_count / max(1, raw_count),
                    100 * (raw_count - clean_count) / max(1, raw_count),
                ],
            )
        )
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
