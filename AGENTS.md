# Project Memory — Session Recommender

Persistent instructions for any agent/session working in this repo.

- **Single source of truth: `PLAN.md`** — read it before doing anything.
- Requirements source: `project_srs.md` (locked decisions; `PLAN.md` applies them with review fixes).

## 🧠 Memory: training environment

*Updated 2026-12-19 (final): everything runs locally.*

- **All code, training and evaluation run locally** on the RTX 3050
  (`torch 2.5.1+cu121` installed in the `py311` env). Exception (user request
  2026-12-19): the GRU4Rec part may also run on Colab via
  `notebooks/gru4rec_colab.ipynb` (same cells as `training.ipynb` Block E).
- **Local environment is `conda activate py311`** (never the system Python 3.14).
- Pipeline notebooks: `01_clean.ipynb` → `02_features.ipynb` → `training.ipynb` (models, GPU).
- Save checkpoints/artifacts to `artifacts/` after every improving epoch; the Streamlit app
  (`app.py`, the only `.py` file) only *loads* artifacts — it never trains, fits, or mines.

## Official project brief — Project 4 (see `PLAN.md` §1b for traceability)

"Session-Based Next-Item Recommendation Application": sequential pattern mining + simple DL
comparison, top-10 recommended items per session, accuracy comparison across methods,
YooChoose/Diginetica dataset, Streamlit/Flask interface. Five numbered requirements:
1. **Cleaning** from nulls & duplicates (data must start dirty)
2. **Preparation** via feature engineering (scaling, encoding, etc.)
3. **Visuals** for the exploration phase and after preparation
4. **Appropriate algorithms** — mining, ML, and/or DL combined
5. **Interface** (a plus) — Streamlit

After the project is done: fill the §1b requirement→evidence matrix with real paths/numbers
in README + report (verify every requirement is demonstrated).

## Locked scope reminders (see `PLAN.md` for details)

- **Implementation style (user decision 2026-12-19):** use notebooks (`.ipynb`), not `.py`
  modules; keep it simple, no overengineering. The only necessary `.py` is `app.py`
  (Streamlit entrypoint). Pipeline stages: `notebooks/01_clean.ipynb`, `02_features.ipynb`;
  all models/training go in `notebooks/training.ipynb`.
- Dataset: YooChoose clicks, most recent **1/64** of sessions; buys file only for one optional plot.
- Split: **24h windows anchored at the last session-end** (test = last 24h, val = previous 24h,
  train = rest). Fit every encoder/scaler/statistic on **train only** — leakage invalidates results.
- Test set is evaluated **exactly once**, after alpha is frozen on val.
- Models: Popularity + transition Rules + PrefixSpan (maxlen 3) + Session-KNN + GRU4Rec + Hybrid.
- Metrics: Recall@10, MRR@10, ms/session via the shared harness in `src/evaluate.py` only.
- Cut (do not build): SASRec, Transformers4Rec, Flask/API serving, hyperparameter search.
- Fixed seed 42 everywhere; save work after every block/epoch.
