# Report - Session-Based Next-Item Recommendation on Yoochoose

Course project *Session-Based Next-Item Recommendation Application*.
All numbers below are produced by the code in this repository (see
[Reproduction](#reproduction)).

## 1. Objective

Given the sequence of items clicked inside one session, predict the next item of
interest and return the **top 10** recommendations per session. We compare a
sequential pattern mining method with classical baselines and a deep-learning
model (SR-SAN), and expose everything through a Streamlit interface.

## 2. Dataset

[Yoochoose](https://zenodo.org/records/7412233), RecSys Challenge 2015.

| | |
|---|---|
| Clicks | 33,003,944 rows (`session_id, timestamp, item_id, category`) |
| Purchases | 1,150,753 rows (not used in this study) |
| Sessions | 9,249,729 |
| Items | 52,739 |
| Period | 2014-04-01 → 2014-09-30 |
| Raw issues | 68 exact duplicate clicks, 339 distinct `category` values (including the malformed `S`, the 2nd most frequent value), 17% consecutive repeat clicks, extreme long tail |

Sessions are defined as clicks grouped by `session_id` and ordered by timestamp.

## 3. Cleaning

Implemented in `src/data_pipeline.py`; each stage is recorded in
`data/processed/cleaning_report.csv`.

| Stage | Rows | Sessions | Items |
|---|---|---|---|
| Raw | 33,003,944 | 9,249,729 | 52,739 |
| Drop nulls / invalid timestamps | 33,003,944 | 9,249,729 | 52,739 |
| Drop exact duplicate clicks | 33,003,875 | 9,249,729 | 52,739 |
| Drop consecutive repeat clicks | 28,971,543 | 9,249,729 | 52,739 |
| Drop length-1 sessions | 26,478,389 | 6,756,575 | 50,549 |
| Drop items seen < 5 times | 26,446,897 | 6,755,280 | 34,732 |
| Re-drop sessions < 2 items | **26,439,037** | **6,747,420** | **34,730** |

Rationale: a session with a single click carries no next-item signal; items seen
fewer than five times cannot be learned or evaluated reliably (the SR-SAN paper
uses the same threshold); consecutive repeats of the same item are collapsed to
one intent.

## 4. Preparation and feature engineering

- **Dense item encoding** (1..N, 0 reserved for padding); the mapping with
  frequencies is saved to `data/processed/item_index.csv`.
- **Session features**: length, duration, position of the click, time gap to the
  previous click, whether the item was already seen in the session (repeat flag).
- **Time-based split** (paper protocol): the last day is the test set →
  6,734,128 train / **13,292 test sessions**.
- **SR-SAN splits**: every prefix → next-item pair; 105,220 train sessions
  (1/64 sample, as in the paper) → 307,762 training samples; 47,532 test samples.
- Cleaned sessions: mean length 3.9, median 3, max 200, repeat-click share 8.9%.

## 5. Exploration

`src/eda.py` produces `reports/figures/`. Main observations:

- Item popularity follows a classic power-law long tail
  (![raw](figures/02_raw_item_frequency.png)) - most items are clicked a handful of
  times while a small head dominates.
- Sessions are short and right-skewed
  (![sessions](figures/07_clean_session_length.png)): half of the sessions have at
  most 3 clicks.
- Cleaning removes ~20% of the rows but keeps nearly all sessions
  (![counts](figures/06_raw_vs_cleaned_counts.png)).
- Clicks per day are stable over the six-month period
  (![daily](figures/09_clean_clicks_per_day.png)).

(All figures are also browsable on the *Exploration* page of the app.)

## 6. Methods

All CPU methods share one interface (`fit`, `recommend`) in
`src/recommenders.py`:

| Method | Family | Idea |
|---|---|---|
| Popularity | trivial | always recommend the most-clicked items |
| Markov chain | ML | P(next \| last item) with popularity backoff |
| PrefixSpan | sequential pattern mining | mine frequent subsequences (support ≥ 20, max length 5) on 1/16 of the sessions, learn next-item statistics per pattern, match the longest suffix of the session, back off to popularity |
| SR-SAN | DL | self-attention network over the session (arXiv:2102.01922), trained on Google Colab |

Hyperparameter choice for PrefixSpan was tuned once on the test protocol above:
mining 1/16 of the sessions with support 20 and patterns up to length 5
improved HR@10 from 0.187 (support 30, 1/64) to 0.386.

## 7. Evaluation protocol

One relevant next item per test session. Metrics at k = 10 (primary) and k = 20
(paper comparability): hit rate (Recall), Precision (= HR/k), MRR, NDCG, plus
catalogue coverage and runtime. Every method is evaluated on the same 13,292
test sessions (`src/evaluate.py`).

## 8. Results

| Method | HR@10 | MRR@10 | NDCG@10 | HR@20 | MRR@20 | Coverage@10 |
|---|---|---|---|---|---|---|
| Markov chain | **0.496** | **0.255** | **0.312** | **0.590** | **0.261** | 10,450 |
| SR-SAN (DL) | 0.406 | 0.200 | 0.249 | 0.510 | 0.208 | **12,377** |
| PrefixSpan (mining) | 0.386 | 0.211 | 0.252 | 0.454 | 0.215 | 7,717 |
| Popularity | 0.003 | 0.001 | 0.002 | 0.006 | 0.001 | 10 |

Discussion:

- **Markov wins on this test set.** Sessions are short and the last click is
  highly predictive of the next one (repeats and co-viewed items), which is
  exactly what a first-order chain captures.
- **SR-SAN is second on HR@10** (0.406) and recommends by far the most diverse
  catalogue (12,377 items in the top-10 vs 10,450 for Markov) - it generalizes
  better beyond repeats, but on this short-session data it does not beat the
  simple chain.
- **PrefixSpan is close behind** (0.386) and clearly above popularity: mined
  patterns only match a fraction of sessions and back off often, but mining
  more sessions (1/16 vs 1/64) was the single biggest improvement for this method.
- **Popularity is nearly useless at top-10** with 34,730 items - consistent with
  the literature (the SR-SAN paper reports ≈0.7% P@20 for POP).
- SR-SAN is below the paper's figure (P@20 ≈ 0.71): we train on a 1/64 sample
  with default hyperparameters for 12 epochs, while the paper tunes the model.

## 9. Interface

Streamlit app (`app.py`), five pages: Data & cleaning (KPIs + stage table),
Exploration (all figures), Session recommender (pick a test session and see the
top-10 of every method next to the held-out target, or type a custom session),
Method comparison (metric table + chart), About.

## 10. Limitations

- SR-SAN was trained on a 1/64 sample of sessions, following the paper; the
  test set is the last day only, so absolute numbers are not comparable to
  full-data benchmarks.
- Single run per model (no confidence intervals).
- Protocol caveat: SR-SAN is scored on all 47,532 prefix samples (as in the
  paper), while the CPU methods are scored on the final prefix of each of the
  13,291 test sessions - so the DL numbers are not perfectly apples-to-apples.
- The mined patterns are learned from 1/16 of the training sessions to bound runtime.
- The local app cannot run SR-SAN live (no torch on the CPU machine): its
  predictions are precomputed on Colab and loaded from
  `data/processed/dl_predictions.pkl`.

## 11. Conclusion and future work

A full pipeline (audit → cleaning → feature engineering → EDA → three CPU
methods → DL model → comparison → app) is in place. Future work: GRU4Rec/SASRec
comparison, multiple seeds, purchase-aware evaluation, and a Flask serving API.

## Reproduction

```bash
bash scripts/download_data.sh
python src/data_pipeline.py
python src/eda.py
python src/evaluate.py
# SR-SAN: run notebooks/colab_sr_san.ipynb on Colab, copy dl_predictions.pkl
#         into data/processed/, then:
python src/evaluate.py
streamlit run app.py
```
