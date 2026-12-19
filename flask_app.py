import json
import sys
from pathlib import Path

from flask import Flask, Response, render_template, request, send_from_directory
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dashboard import MODELS, catalog, comparison_figure, eda_figures, exploration, metrics, recommend, explanation
from product_art import product_art

app = Flask(__name__)


@app.get("/assets/<path:name>")
def assets(name):
    return send_from_directory(ROOT / "assets", name)


@app.get("/plotly.js")
def plotly_js():
    return Response(get_plotlyjs(), mimetype="application/javascript")


@app.get("/art/<int:number>")
def art(number):
    if number < 1:
        return "", 404
    return Response(product_art(number)[1], mimetype="image/svg+xml")


@app.get("/")
def overview():
    status = {name: (ROOT / "artifacts" / name).exists() for name in
              ["eda_summary.json", "mining_models.joblib", "sknn.joblib",
               "gru4rec.pt", "srsan.pt", "metrics.json"]}
    return render_template("dashboard.html", page="Overview", summary=exploration(), status=status)


@app.get("/exploration")
def exploration_page():
    figures = eda_figures(exploration()) if exploration() else {}
    images = [name for name in ["matched_sessions.png", "compare_lengths.png", "compare_categories.png",
              "compare_activity.png", "standardized_features.png", "time_diff_histograms.png",
              "hour_weekday_heatmap.png", "transition_top30.png", "retained_clicks.png"]
              if (ROOT / "assets" / name).exists()]
    return render_template("dashboard.html", page="Data exploration", images=images,
                           figures={k: json.loads(v.to_json()) for k, v in figures.items()})


@app.get("/comparison")
def comparison():
    values = metrics()
    figure = json.loads(comparison_figure(values).to_json()) if values else None
    return render_template("dashboard.html", page="Model comparison", metrics=values, figure=figure)


@app.route("/recommendations", methods=["GET", "POST"])
def recommendations():
    labels = catalog()
    selected = []
    predictions = None
    error = None
    if request.method == "POST":
        try:
            selected = [int(v) for v in request.form.getlist("item") if v]
            if not 2 <= len(selected) <= 5 or len(set(selected)) != len(selected):
                raise ValueError("Choose 2–5 distinct items in browsing order.")
            predictions = recommend(selected)
        except ValueError as exc:
            error = str(exc)
    return render_template("dashboard.html", page="Recommendations", labels=labels,
                           selected=selected, predictions=predictions, error=error,
                           models=MODELS, product_art=product_art, explanation=explanation)


if __name__ == "__main__":
    app.run()
