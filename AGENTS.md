# Project Memory — Session Recommender

Persistent instructions for any agent/session working in this repo.

- **Single source of truth: `PLAN.md`** — read it before doing anything.
- Requirements source: `project_srs.md` (locked decisions; `PLAN.md` applies them with review fixes).

## 🧠 Memory: training happens on Google Colab — every training step

*Recorded by the user on 2026-12-19. Do not override; do not train locally.*

- **All training steps run on Google Colab (GPU runtime)** in `notebooks/colab_training.ipynb`:
  - Block D — fitting Popularity / Rules / PrefixSpan / Session-KNN + val evaluations
  - Block E — GRU4Rec training, **including the 200-example smoke-test epoch**
  - Block F — hybrid alpha grid-search (val only) + final test evaluation runs
- **Never train on the local machine** (its RTX 3050 is not to be used for training, even for
  smoke tests). Local machine is only for: writing code, Block A/B data prep, tiny non-training
  checks (e.g. toy eval unit test), and running the Streamlit app (Block G).
- **Local environment is `conda activate py311`** — never the system Python (3.14).
- **Colab flow (PLAN.md §3):** GPU runtime → log `!nvidia-smi` / `torch.cuda.is_available()`
  (never assume GPU type) → mount Google Drive → sync code + `data/processed/` + prep artifacts
  via zip upload → train → save checkpoints/artifacts to Drive **after every improving epoch**
  → **download artifacts into local `artifacts/` before ending the Colab session**. On disconnect,
  remount and resume from the Drive checkpoint.
- The Streamlit app (`app.py`) only *loads* artifacts — it never trains, fits, or mines.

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
  all models/training go in `notebooks/colab_training.ipynb`.
- Dataset: YooChoose clicks, most recent **1/64** of sessions; buys file only for one optional plot.
- Split: **24h windows anchored at the last session-end** (test = last 24h, val = previous 24h,
  train = rest). Fit every encoder/scaler/statistic on **train only** — leakage invalidates results.
- Test set is evaluated **exactly once**, after alpha is frozen on val.
- Models: Popularity + transition Rules + PrefixSpan (maxlen 3) + Session-KNN + GRU4Rec + Hybrid.
- Metrics: Recall@10, MRR@10, ms/session via the shared harness in `src/evaluate.py` only.
- Cut (do not build): SASRec, Transformers4Rec, Flask/API serving, hyperparameter search.
- Fixed seed 42 everywhere; save work after every block/epoch.
