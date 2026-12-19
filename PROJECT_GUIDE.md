# Session-Based Next-Item Recommendation Application

## Goal

Given an ordered sequence of YooChoose clicks, recommend up to ten unseen
items. Compare mining, item similarity and neural models using the same
held-out sessions. Item IDs displayed in the app are the original IDs.

## Setup

Run commands from the project directory in the Conda environment.

```bash
cd /home/mo22zy/projects/session-recommender
conda activate py311
pip install -r requirements.txt
```

Place the headerless click file at `data/raw/yoochoose-clicks.dat`. Its columns
are session ID, timestamp, item ID and category. The full file is large.
The preparation notebook currently loads it into memory, so sufficient RAM
is needed.

## Preparation and exploration

Open `notebooks/01_clean_eda_features.ipynb` with the py311 kernel and run
the cells in order from the project root or notebooks directory.

The enhanced EDA also writes `artifacts/eda_summary.json` and comparison
figures in `assets/`. Full raw statistics describe all clicks. Matched-session
plots compare the same retained sessions before and after filtering. The
clean sample includes the 1/64 selection, so full-raw versus clean differences
also reflect sampling. Session lengths of 20 include longer sessions.
The notebook needs substantial RAM for the full raw file.

Explore missing values, exact duplicates, category counts, session lengths,
hour and weekday activity, item popularity, retained click share and scaled
feature distributions in either dashboard. The prepared plots also include
time differences and transitions among the top 30 items.

The notebook removes missing IDs and consecutive duplicate clicks, fills
missing categories, filters infrequent items and short sessions, and selects
the most recent 1/64 of eligible sessions. It saves the cleaned clicks and
before/after statistics. The first plots show cleaned session lengths, item
frequency and cleaning statistics.

Sessions are assigned by their last timestamp. The latest UTC day is test,
the preceding day is validation and earlier sessions are training data.
Item IDs are encoded from training data, with zero reserved for padding and
an unknown ID for unseen items. Time differences, popularity and session
length are log transformed and standardized using training statistics.
Category frequency and calendar features are also calculated. The current
recommendation models consume item sequences; the other calculated features
are used for exploration and are not model inputs.

The notebook writes `data/processed/`, `data/for_colab/`,
`artifacts/encoders.joblib`, `artifacts/scaler.joblib`,
`artifacts/n_items.json` and `artifacts/clean_stats.json`.
Plots in `assets/` include time differences before and after log transformation,
hour by weekday activity and transitions among the top items.

## Local models

```bash
python src/models_mining.py
python src/model_sknn.py
```

The mining script saves popularity counts, adjacent transition rules with
confidence and lift, and sequential patterns. PrefixSpan uses a bounded
sample and patterns up to length three. The current script falls back to
contiguous patterns if PrefixSpan is unavailable or fails. Session-KNN
builds a sparse item cosine similarity matrix from shared sessions and
weights the last three clicks by 1, 0.7 and 0.4.

## Neural models

Upload `data/for_colab/` and `artifacts/n_items.json` to Colab, keeping
their directory structure under `/content`. Open
`notebooks/train_gru4rec.ipynb`, select a GPU runtime and run all cells.
Download `artifacts/gru4rec.pt` to the local `artifacts/` directory.
The notebook trains an embedding, GRU and output layer and selects the
checkpoint using validation Recall@10.

Optionally repeat with `notebooks/train_srsan.ipynb` and download
`artifacts/srsan.pt`. This is a simplified self-attention comparison inspired
by SR-SAN. The original reference is in `SR-SAN-master/`.
Local evaluation loads neural weights on CPU.

## Evaluation and application

```bash
python src/run_all_eval.py
streamlit run app.py
```

For the Flask dashboard, install the updated requirements and run

```bash
pip install -r requirements.txt
python flask_app.py
```

Open the URL printed by Flask, usually http://127.0.0.1:5000.
Both interfaces use the same saved models and show Popularity, Rules,
PrefixSpan, Session-KNN, GRU4Rec, SR-SAN and Hybrid separately. The product
illustrations are demo artwork assigned to anonymous items. Restart the
dashboard after replacing model artifacts to refresh its cached models.

Evaluation requires both local model artifacts and the GRU checkpoint.
It selects the hybrid weight on validation prefixes and evaluates on up to
20,000 deterministic test prefixes. Recall@10 is the fraction of targets
in the top ten. MRR@10 averages the reciprocal rank of a hit, with zero
for misses. Average milliseconds measures prediction time. Results are
also grouped by prefix length. Items already in the prefix are excluded.
The script saves `artifacts/metrics.json`, `artifacts/hybrid_alpha.json`
and `assets/metrics_comparison.png`.

Open the Streamlit URL shown in the terminal. The EDA tab displays saved
plots and cleaning statistics. The recommendations tab accepts ordered
items and displays mining, GRU and hybrid results. The metrics tab shows
the saved comparison.

## Troubleshooting

- Missing parquet files mean the preparation notebook needs to finish first.
- Missing model artifacts mean the corresponding training step must finish.
- Use the same item mapping for training and inference. Rerun training if
  the preparation data or mapping changes.
- If imports fail, check that `python` points to the activated py311
  environment and reinstall `requirements.txt`.
- If Colab cannot find files, check the paths under `/content`.
- Large raw files and similarity matrices can require substantial memory.

## GRU training and validation

The GRU notebook now allows up to ten epochs and stops after three consecutive
epochs without a new best validation Recall@10. Each epoch prints training
loss and validation recall. The best weights are restored before reporting
test metrics. Training examples are shuffled each epoch.

Validation and test ranking exclude padding, unknown IDs and clicks already
in the input. Repeated target items therefore count as misses under the
project's unseen-item recommendation rule. Earlier saved notebook outputs
reflect the previous evaluation procedure. Rerun the GRU notebook and
download the new checkpoint to obtain results from the updated procedure.
Additional epochs may or may not improve validation recall.
