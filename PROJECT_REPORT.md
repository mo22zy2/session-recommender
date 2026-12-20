# Session-Based Next-Item Recommendation Application

## 1. Introduction

This project explores how a recommendation system can predict the next item
in a browsing session. Given an ordered sequence of clicks, the system ranks
items and returns up to ten recommendations. The project uses YooChoose click
data and compares sequential mining, similarity-based methods and neural
networks.

## 2. Data preparation

The preparation notebook, `notebooks/01_clean_eda_features.ipynb`, loads the
raw click data and examines sessions, items, timestamps and categories.
The cleaning process removes required-ID nulls and consecutive duplicate
clicks, filters infrequent items and short sessions, and retains approximately
the most recent 1/64 of sessions.

The saved cleaning summary records 33,003,944 raw rows and 447,584 retained
rows across 105,465 sessions. The change includes filtering and sampling.
These figures come from `artifacts/clean_stats.json`.

Exploratory plots show session lengths, item popularity, category frequencies,
click activity and changes after cleaning. The notebook also produces
time-difference distributions, a weekday/hour heatmap and a transition matrix.
The plots are saved in `assets/`.

## 3. Splitting and features

Sessions are assigned to train, validation or test using their final click
timestamp. The last day forms the test split, the preceding day forms
validation and earlier sessions form training. Keeping each session together
prevents its clicks from appearing in multiple splits.

The notebook fits the item mapping and numerical scaler using training data.
Known items receive integer IDs from 1 to N, zero is reserved for padding,
and N+1 represents unknown items. It derives time differences, hour, weekday,
session length, item popularity and category frequency. Selected numerical
features receive a log transformation and standardization for analysis.

Encoded item sequences are saved in `data/for_colab/`. Encoders, the scaler
and the item count are stored in `artifacts/`.

## 4. Recommendation methods

| Method | How it works |
|---|---|
| Popularity | Ranks items by training click frequency. It supplies a simple baseline. |
| Rules | Counts adjacent item transitions and scores supported transitions using confidence and lift. |
| PrefixSpan | Mines frequent ordered patterns and matches recent clicks against stored patterns. The implementation also has a contiguous-pattern fallback. |
| Session-KNN | Computes item-item cosine similarity from shared sessions and sums similarities for the last three clicks with weights 1.0, 0.7 and 0.4. |
| GRU4Rec | Embeds item IDs, processes the sequence with a gated recurrent unit and uses a linear layer to score next items. |
| SR-SAN | Uses item embeddings and a self-attention encoder, then scores items from the last observed position. |
| Hybrid | Blends normalized scores. Short prefixes use Rules, PrefixSpan and KNN equally; longer prefixes use a validation-selected GRU/KNN weight. |

The mining and KNN models are built locally. The GRU and SR-SAN training
notebooks run in Colab and save checkpoints for local CPU inference. The
current self-attention implementation has no explicit positional embeddings,
which limits how it represents the order of earlier clicks.

## 5. Evaluation

The evaluation expands each session into prefixes and next-item targets.
Previously clicked items are excluded from recommendations. The evaluator
uses up to 20,000 sampled prefixes with a fixed seed and reports Recall@10,
MRR@10, Recall@5, MRR@5, NDCG@10, Precision@10 and average prediction time.
It also reports results for prefix lengths 1–2, 3–5 and 6+.

Recall@10 measures how often the target appears in the first ten results.
MRR@10 rewards placing the target near the top. NDCG@10 also discounts lower
positions. The saved run contains 1,405 test prefixes.

### Saved test results

| Model | Recall@10 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 0.0327 | 0.0171 | 0.0208 |
| Rules | 0.2683 | 0.1546 | 0.1818 |
| PrefixSpan | 0.1203 | 0.0733 | 0.0846 |
| Session-KNN | **0.3943** | 0.1968 | **0.2435** |
| GRU4Rec | 0.3843 | **0.2000** | 0.2433 |
| SR-SAN | 0.3829 | 0.1943 | 0.2389 |
| Hybrid | 0.3352 | 0.1777 | 0.2148 |

The source is `artifacts/metrics.json`. The saved Hybrid weight is 0.4 for
the GRU component in the longer-prefix blend. The comparison plot is available
in `assets/metrics_comparison.png`.

## 6. Application and reproducibility

The application loads saved model artifacts and displays top-ten results.
Product thumbnails are illustrative because YooChoose does not provide
verified product photos. The image preparation script is
`src/fetch_item_images.py`, with mappings in `artifacts/item_images.json`.

From the project root, install dependencies and run the local model and
evaluation scripts.

```bash
pip install -r requirements.txt
python src/models_mining.py
python src/model_sknn.py
python src/run_all_eval.py
```

The evaluation requires the GRU checkpoint. To rebuild neural checkpoints,
run the corresponding Colab notebooks and place the saved files in
`artifacts/`. Rebuilding the prepared data requires the raw YooChoose file
and the preparation notebook.

## 7. Conclusion

The saved results show that Session-KNN achieved the highest Recall@10
(39.43%) and NDCG@10 (0.2435). GRU4Rec achieved the highest MRR@10 (0.2000),
indicating slightly better placement of correct recommendations on average.
The current Hybrid reached 33.52% Recall@10 and did not outperform either
of those methods on this test set.

The results demonstrate the value of learning from items that co-occur in
sessions. They also show why combining models should be evaluated carefully.
Session-KNN is a strong practical baseline for this dataset. Future work could
investigate the short-prefix blend on validation data and examine performance
by prefix length before changing the final model.

These findings apply to the retained recent-session sample and the project's
ranking procedure. Different sampling, candidate selection or training data
could change the comparison.
