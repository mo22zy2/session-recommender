# Function guide

This guide explains the Streamlit project, its preparation notebooks and the
local recommendation scripts. Item IDs are encoded integers during modeling.
The original item IDs are preserved in the encoder artifact.

## Preparation and exploration

The preparation notebook reads the raw click file, handles missing IDs and
categories, removes consecutive repeated clicks, filters rare items and short
sessions, and retains recent sessions. It then splits whole sessions by their
last timestamp and fits encoders and scaling on training data.

The notebook's `prepare(frame)` sorts clicks, calculates time differences,
calendar features, session length, popularity and category frequency, applies
the fitted scaler and returns encoded item lists. The sequence models use
those item lists. The other features support exploration.

The exploration helpers in `src/eda_dashboard.py` provide the following.

- `summarize(frame)` calculates counts, missing values, exact duplicates,
  session lengths, popularity, categories and activity. These summaries let
  the dashboard draw charts without loading the entire raw dataset.
- `save_summary(path, summary)` writes the summaries to JSON for reuse.
- `plot_summaries(raw, clean, root)` saves comparisons of the full raw data
  and retained clean sample. Retention includes filtering and sampling.
- `plot_matched(matched, clean, root)` compares the same retained sessions
  before and after cleaning, helping separate filtering from sampling.
- `plot_scaled(frame, root)` plots standardized features to show their
  distributions after transformation.

## Mining and similarity

In `src/models_mining.py` the `build_models` function counts items and
adjacent transitions, calculates confidence and lift, and mines a bounded
sample with PrefixSpan. The `main` function loads training sequences and
saves the resulting artifact.

- `score_popularity(popularity, prefix)` returns item frequencies as a
  simple baseline.
- `score_rules(rules, popularity, prefix)` scores candidates using the
  last clicked item and its learned transitions.
- `score_prefixspan(patterns, popularity, prefix)` matches the last one
  or two items against patterns and uses popularity when no match exists.

PrefixSpan can fall back to contiguous patterns if mining fails or produces
no patterns. That fallback has different semantics from subsequence mining.

In `src/model_sknn.py`, `build_sknn(sessions)` creates a sparse
item-by-item cosine similarity matrix from shared sessions. `score_sknn`
combines similarity rows for the last three clicks with decreasing weights.
Its `main` function saves the matrix and item index.

## Neural models and hybrid

The GRU notebook's `GRU4Rec` class embeds item IDs, processes the sequence
with a GRU and projects the last hidden state to item scores. The local class
in `src/run_all_eval.py` loads the same weights for CPU inference.

The SR-SAN notebook's `SR_SAN` class uses a transformer encoder and an
output layer. The matching class in `src/model_srsan.py` supports local
inference. This is a simplified model inspired by the SR-SAN paper.
`load_srsan` loads its checkpoint and `score_srsan` returns item scores.
`load_gru` loads the GRU checkpoint.

Both training notebooks define these functions.

- `make_examples` expands sessions into prefix and next-item pairs.
- `batches` pads examples and supplies batches for training or evaluation.
- `forward` computes model outputs from a batch of item sequences.
- `ranking_logits` masks padding, unknown and previously clicked items.
- `recall_at_10` measures validation recall for checkpoint selection.
- `metrics` reports recall and reciprocal rank using the best checkpoint.

In `src/hybrid.py`, `normalize` rescales scores to a common range.
`blend` averages normalized model scores. `weighted_blend` combines two
normalized scores using alpha. `gru_scores` converts GRU output to item
scores. `choose_alpha` selects the weight using validation recall.

## Evaluation

In `src/evaluate.py`, `load_sessions` reads session lists or groups click
rows into ordered sessions. `make_prefixes` creates prediction examples
and samples up to 20,000 with a fixed seed. `top10` ranks candidates and
excludes items already clicked. `evaluate` measures recall, reciprocal rank,
normalized discounted gain, precision, recommendation diversity and latency.
It also reports recall and reciprocal rank by prefix length. `save_json`
writes a JSON result to disk.

The `main` function in `src/run_all_eval.py` loads artifacts, selects
hybrid alpha on validation data, evaluates the models on test data and
writes the metrics and comparison plot. Its `_blend` helper is a legacy
implementation; the current evaluation uses the functions in `hybrid.py`.
The `main` function in `src/split.py` provides a standalone time split
for an existing cleaned parquet file.

## Streamlit

The functions in `src/dashboard.py` keep model loading and scoring in one
place. `read_json` reads saved summaries and metrics. `load_models`
caches the trained artifacts. `catalog` assigns display numbers to
anonymous items. `recommend` returns ranked results for each model.
`metrics` loads the saved evaluation and `exploration` loads the EDA
summary. `eda_figures` builds interactive exploration charts and
`comparison_figure` builds the model comparison chart.

`product_art` in `src/product_art.py` generates a consistent SVG
illustration and label for an anonymous item. The artwork is illustrative
and does not identify actual YooChoose products. The `cards` function in
`app.py` displays those illustrations in the recommendation view.

## Reading the results

Recall@10 measures how often the next item appears in ten recommendations.
MRR@10 rewards earlier hits. NDCG@10 discounts hits by rank.
Precision@10 divides hits by ten times the number of predictions. With one
target per prefix, it is proportional to Recall@10. The recommended-item
count measures how many distinct items appeared across lists. The latency
column is average prediction time in milliseconds.

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the run sequence.
