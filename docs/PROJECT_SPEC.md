# Project Specification - Session-Based Next-Item Recommendation

Course project: *Session-Based Next-Item Recommendation Application*
Dataset: **Yoochoose** (RecSys Challenge 2015) · Interface: **Streamlit**

## 1. Objective

Given the sequence of items a user clicked inside one session, predict the next
item of interest and return the **top 10** recommendations per session. Compare
a **sequential pattern mining** method against classical baselines and a
**deep-learning** model (SR-SAN), and expose everything through a Streamlit app.

## 2. Data

| | |
|---|---|
| Source | Yoochoose clicks, Zenodo record 7412233 (`scripts/download_data.sh`) |
| Columns | `session_id, timestamp, item_id, category` |
| Rows | 33,003,944 clicks (+ 1,150,753 purchase events, unused) |
| Raw issues | 68 exact duplicate clicks, 1 malformed category value (`S`), 17% consecutive repeat clicks, long rare-item tail |
| Storage | raw data stays local (`data/` is gitignored); processed artifacts in `data/processed/` |

**Session definition:** clicks grouped by `session_id`, ordered by timestamp.

## 3. Pipeline (spec items 1-2)

Implemented in `src/data_pipeline.py`; every stage is logged to
`data/processed/cleaning_report.csv`.

1. **Raw audit** - nulls, exact duplicates, category anomalies, date range.
2. **Cleaning**
   - drop null / invalid timestamps
   - drop exact duplicate clicks
   - drop consecutive repeat clicks (same item twice in a row)
   - drop length-1 sessions
   - drop items seen < 5 times (as in SR-SAN paper), re-drop sessions < 2 items
3. **Preparation / feature engineering**
   - dense item encoding (1..N, 0 reserved for padding), mapping saved to `item_index.csv`
   - position in session, time gap, repeat-item flag, session length, duration
   - time-based split: last day = test (paper protocol)
   - SR-SAN splits: all prefix -> next-item pairs; 1/64 of train sessions for the DL model
4. **Artifacts** - `clicks_clean.pkl`, `sessions_{train,test}.pkl`,
   `train_1_64.txt`, `test.txt`, `item_index.csv`, `cleaning_report.csv`, `stats.json`.

## 4. Visualizations (spec item 3)

`src/eda.py` -> `reports/figures/*.png`, also shown in the app:

*Before preparation:* session-length histogram, item long tail (log-log), clicks
per day, top-20 items, category anomalies, raw-vs-cleaned counts.

*After preparation:* session lengths, item popularity, clicks per day, top-20
encoded items, repeat vs new clicks, session duration, train/test split.

## 5. Methods (spec item 4)

All CPU methods share one interface (`fit`, `recommend`) in `src/recommenders.py`:

| Method | Family | Idea |
|---|---|---|
| Popularity | trivial | most clicked items |
| Markov chain | ML | `P(next \| last item)` with popularity backoff |
| PrefixSpan | sequential pattern mining | frequent subsequences + next-item statistics, longest-suffix matching |
| SR-SAN | DL | self-attention over the session (arXiv:2102.01922), trained on Colab |

## 6. Evaluation

Same test sessions for every method; one relevant item per session.
**Primary metrics @10:** HR (=Recall), Precision, MRR, NDCG; also @20 to stay
comparable with the paper; plus catalogue coverage and runtime.
Harness: `src/evaluate.py` -> `reports/results.csv`, `reports/results.json`,
per-session top-k in `data/processed/recommendations.pkl`.

## 7. Application (spec item 5)

`app.py` (Streamlit):

1. **Data & cleaning** - dataset KPIs, raw audit, stage-by-stage cleaning table.
2. **Exploration** - all before/after figures.
3. **Session recommender** - pick a test session (shows the held-out target and
   whether each method hit it) or type a custom session for live top-10s.
4. **Method comparison** - metric table + bar chart.
5. **About** - dataset, paper, repo links.

## 8. Deliverables

- [x] cleaning + preparation pipeline with a cleaning report
- [x] exploration notebook/script with before/after visuals
- [x] three CPU methods + SR-SAN on Colab
- [x] shared evaluation harness, top-10 output
- [x] Streamlit interface
- [x] project specification (this file) and updated README

## 9. Acceptance criteria

- `python src/data_pipeline.py` produces all processed artifacts and the report.
- `python src/eda.py` produces at least 10 figures.
- `python src/evaluate.py` prints a comparison table that includes every method
  whose artifacts are present.
- `streamlit run app.py` runs the five pages on a laptop without a GPU.
- Repo contains no raw data file.

## 10. Risks / limitations

- SR-SAN is trained on a 1/64 sample and evaluated on the last-day test set,
  following the paper, so absolute numbers are lower than on the full data.
- The DL model cannot run inside the local app (no torch on the CPU machine);
  its predictions are precomputed on Colab and loaded from
  `data/processed/dl_predictions.pkl`.
- Single run per model (no confidence intervals) except where multiple seeds are used.
