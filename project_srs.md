# Session-Based Next-Item Recommendation Application: 24-Hour Plan (YooChoose)

## 0. Locked Decisions (do not revisit)

| Decision | Choice | Why |
|---|---|---|
| Dataset | YooChoose clicks (+ buys for one extra plot) | Already chosen |
| Cleaning | Raw YooChoose clicks are cleaned in `src/clean.py` | The submitted pipeline must demonstrate null and duplicate handling |
| Data size | Most recent **1/64** of sessions after cleaning | Everything trains in minutes |
| Split | **Time-based**: last day = test, day before = val, rest = train | Random split leaks future into train |
| Mining tier | Popularity + transition rules (confidence/lift) + PrefixSpan (len <= 3, high min_support) | Required by the brief |
| ML tier | **Session-KNN** (item co-occurrence, cosine) | Brief asks for mining + ML + DL; strong and fast |
| DL tier | **GRU4Rec** in PyTorch | Simple, fast, strong on short sessions |
| Hybrid | Normalized score blend, alpha tuned on val | Fixed 0.8/0.2 is not valid across different score scales |
| Metrics | Recall@10, MRR@10, ms/session | Required |
| UI | Streamlit, 3 tabs, loads pre-trained artifacts | Never train inside the app |

**Cut for the deadline:** SASRec, Transformers4Rec, Flask, ablations, hyperparameter search.

## 1. Timeline (about 16 working hours)

| Block | Hours | Deliverable |
|---|---|---|
| A. Clean + raw EDA | 2 | `clean.py`, before/after stats, 2 raw plots |
| B. Features + post-prep plots | 2 | `features.py`, 2 post-prep plots |
| C. Split + eval harness | 1 | `evaluate.py` (Recall@10, MRR@10) |
| D. Mining + Session-KNN | 2.5 | `popularity`, `rules`, `prefixspan`, `sknn` results |
| E. GRU4Rec | 2.5 | trained model, val/test metrics |
| F. Hybrid + results table | 1 | alpha tuned, final metrics JSON |
| G. Streamlit app | 2.5 | `app.py` with 3 tabs |
| H. README + report + demo run | 2 | README, short report, rehearsed demo |

Sleep in between. If behind schedule, drop PrefixSpan to a small sample, never drop the eval or the app.

## 2. Steps

### A. Cleaning (`src/clean.py`)
1. Read raw with explicit column names and parsed timestamps.
2. **Record "before" stats**: rows, nulls per column, duplicate count, session length distribution.
3. Drop rows with null `SessionID` or `ItemID`. Fill `Category` nulls with `"Unknown"`.
4. Drop **consecutive** duplicates only (same session, same item, back to back).
5. Sort by `(SessionID, Timestamp)`.
6. Filter items with fewer than 5 clicks, then sessions with length < 2. Repeat until stable.
7. Keep the most recent 1/64 of sessions by timestamp. Save as parquet.
8. Record "after" stats.

Plots: session length (log-y), item long-tail (log-log), missing/duplicates summary chart.

### B. Features (`src/features.py`)
- `Time_Diff`, `Hour_of_Day`, `Day_of_Week`, `Session_Length`, `Item_Popularity`.
- Fit encoders, popularity, and scalers **on train only**. Unseen items map to `UNK`.
- ItemID to `1..N` (0 = padding). Category: frequency encoding.
- `log1p` then `StandardScaler` on `Time_Diff`, `Item_Popularity`, `Session_Length`.

Plots: raw vs `log1p(Time_Diff)` histogram, hour x weekday heatmap (top-30 item transition matrix if time allows).

### C. Evaluation harness (`src/evaluate.py`)
- Every test session expands into prefixes `[i1..ik]` with target `i(k+1)`.
- Same candidate rule for all models: exclude items already in the prefix.
- Recall@10 = target in top-10. MRR@10 = 1/rank if in top-10, else 0.
- Time inference per model and report breakdown by session length (1-2, 3-5, 6+).

### D. Mining and ML
- **Popularity:** top-10 from train.
- **Rules:** transition counts A to B, confidence, lift, min support 5. Score by confidence of the last item.
- **PrefixSpan:** mine on a sample of train sessions, max pattern length 3, tune min_support so it finishes in minutes. Match the last 1-2 items to patterns.
- **Session-KNN:** item-item cosine from co-occurrence within sessions, aggregate scores from the last k items with decaying weights.

### E. GRU4Rec (`src/models/gru4rec.py`)
- `Embedding(N+1, 128, padding_idx=0)` -> `GRU(128)` -> `Linear(N)` with CrossEntropy.
- Adam lr 1e-3, batch 512, 3-5 epochs on a Colab GPU, early stop on val Recall@10.
- If N is too large for memory, keep top-K most frequent items or use sampled softmax.
- Save weights and encoders to `artifacts/`.

### F. Hybrid
- Min-max normalize each model's scores per session.
- Short sessions (<= 2 clicks) or rare last item: blend Rules + PrefixSpan + SKNN.
- Otherwise: `alpha * GRU + (1 - alpha) * SKNN`, grid-search alpha in 0..1 on val.
- Write final metrics to `artifacts/metrics.json`.

### G. Streamlit (`app.py`)
- **Tab 1:** toggle Raw / Prepared, show stats and saved plots.
- **Tab 2:** pick 2-5 items from the top 500, show Top-10 for Mining, GRU4Rec, Hybrid side by side.
- **Tab 3:** metrics table and bar chart (Recall@10, MRR@10, ms/session).
- `@st.cache_resource` for models, `@st.cache_data` for stats.

### H. Delivery
- README with run commands and results table.
- Short report: problem, pipeline, plots, results, analysis of why each model won or lost, limitations.
- Rehearse the demo once with a 3-item session.

## 3. Final Checklist
- [ ] Cleaning from raw: nulls and duplicates
- [ ] Scaling and encoding
- [ ] Visuals before and after preparation
- [ ] Mining + ML + DL (+ hybrid)
- [ ] Top-10 per session and accuracy comparison
- [ ] Streamlit interface
- [ ] Fixed random seeds

## 4. Main Risks Tomorrow
- **Leakage:** any statistic fit on the full data invalidates results.
- **PrefixSpan too slow:** reduce sample, max length, or raise min_support. Do not wait for it.
- **GRU memory:** limit item vocabulary.
- **Colab disconnects:** save artifacts to disk after every stage.
