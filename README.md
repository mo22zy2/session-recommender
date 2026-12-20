# Session-Based Next-Item Recommendation Application

Predict the next YooChoose click from an ordered browsing session and compare
seven recommendation methods. The Streamlit dashboard lets you browse the
catalog, build a session and read each model's top-10 recommendations, while
the evaluation script stores shared metrics for every model.

## Results

The saved run evaluates every model on the same 1,405 test prefixes and the
same training catalog.

| Model | Recall@10 | MRR@10 |
|---|---:|---:|
| Popularity | 0.0327 | 0.0171 |
| Rules | 0.2740 | 0.1560 |
| PrefixSpan | 0.1246 | 0.0743 |
| Session-KNN | **0.3943** | 0.1968 |
| GRU4Rec | 0.3843 | **0.2000** |
| SR-SAN | 0.3829 | 0.1943 |
| Hybrid | 0.3352 | 0.1777 |

Saved metrics live in `artifacts/metrics.json`; the Hybrid weight selected on
validation data is in `artifacts/hybrid_alpha.json`.

## Setup

Use Python 3.11 from the project root.

```bash
conda create -n py311 python=3.11
conda activate py311
pip install -r requirements.txt
```

## Run the application

Prepared data, demo catalog names and trained checkpoints are included.

```bash
streamlit run app.py
```

- **Overview** shows the raw and clean dataset sizes.
- **Data exploration** displays the saved preparation plots.
- **Recommendations** lets you search the catalog by demo name, model code or
  ItemID, add items in browsing order, remove or clear the session, and compare
  model tabs.
- **Model comparison** shows the saved metrics table, chart and evaluation plots.

## Rebuild the pipeline

1. Download the [YooChoose dataset](https://zenodo.org/records/7412233) and put
   the click file at `data/raw/yoochoose-clicks.dat`. Raw data is excluded from
   Git. The full file requires substantial memory.
2. Run `notebooks/01_clean_eda_features.ipynb` from the project folder. It cleans
   clicks, splits sessions by final timestamp, encodes items and scales elapsed
   time using training data. Exploration plots are saved in `assets/`.
3. Build the local models.

   ```bash
   python src/models_mining.py
   python src/model_sknn.py
   ```

4. Reuse the included neural checkpoints or train on Colab. Upload
   `data/for_colab/` and `artifacts/n_items.json` with their directory structure,
   run `notebooks/train_gru4rec.ipynb` and `notebooks/train_srsan.ipynb` on a GPU,
   and download the checkpoints to `artifacts/`. Local scripts only run inference.
5. Evaluate and plot.

   ```bash
   python src/run_all_eval.py
   python src/plot_metrics.py
   ```

## How evaluation works

- Sessions are split by their final click: the last day is test, the preceding
  day is validation, everything earlier is train.
- Every model is scored on the same sampled prefix-target pairs, the same
  train-ID catalog, the same exclusion of items already in the prefix and the
  same ascending-ID tie break.
- Short recommendation lists are filled from training popularity so every model
  returns ten eligible items.
- The Hybrid weight is chosen on validation prefixes only, then all models are
  evaluated on test prefixes.

The script saves `artifacts/metrics.json`, `artifacts/hybrid_alpha.json` and
`assets/metrics_comparison.png`; `src/plot_metrics.py` adds the prefix-length
and accuracy-vs-inference-time plots without re-running the models.

## Project structure

- `notebooks/` - preparation and GPU training notebooks
- `src/` - splitting, catalog icons, model scoring and evaluation
- `data/processed/` - cleaned clicks and time-based splits
- `data/for_colab/` - encoded session sequences
- `artifacts/` - mappings, checkpoints, metrics and the selected Hybrid weight
- `assets/` - preparation and evaluation plots

## Notes

Catalog names and SVG icons are consistent examples assigned per ItemID
(`src/catalog_icons.py`); YooChoose has no verified product names or photos.
The demo model code includes the original ItemID. Time scaling is for
educational analysis - the recommendation models primarily consume item
sequences. Existing mappings are reused when rebuilding with matching training
items to keep the checkpoints compatible.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the methods and conclusion.
